#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::type_complexity,
    clippy::useless_vec,
    clippy::needless_range_loop,
    clippy::default_constructed_unit_structs
)]

//! P4 — Kafka wire-format parser bench. Apples-to-apples vs an
//! inline hand-rolled parity baseline. Three workloads:
//! length-prefix peek, frame parse, full header parse.
//!
//! incumbents (versions pinned in Cargo.toml):
//!   - kafka-protocol 0.17 — typed Kafka wire-protocol decoder. Design
//!     point is owned `RequestHeader` decoding with an IndexMap of
//!     tagged fields, used by full kafka clients/brokers in Rust.
//!     (Cargo.toml comment about 0.13 failing was stale: upstream
//!     fixed multiple-applicable-items errors by 0.14; 0.17 builds
//!     cleanly with default-features = false.)
//!
//! groups (and design-favors per workload):
//!   - kafka_peek_size           design-favors: neither
//!     (4-byte BE length prefix — primitive op, no incumbent at
//!     this layer; both proxima and parity are trivial)
//!   - kafka_frame_parse         design-favors: neither
//!     (length-prefix + slice borrow; same shape)
//!   - kafka_header_parse        design-favors: incumbent
//!     (kafka_protocol::messages::RequestHeader::decode engages the
//!     incumbent's canonical decode path; proxima borrows from
//!     &[u8] vs incumbent's owned RequestHeader+IndexMap — delta
//!     includes scope reduction, like prost-vs-proxima in P9b.)

use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};

use proxima_protocols::kafka::{
    parse_frame as proxima_parse_frame, parse_request_header as proxima_parse_header,
    peek_frame_size as proxima_peek_size,
};

#[allow(dead_code)]
struct ParityHeader<'a> {
    api_key: i16,
    api_version: i16,
    correlation_id: i32,
    client_id: Option<&'a [u8]>,
}

#[inline(always)]
fn parity_peek_size(buf: &[u8]) -> Option<u32> {
    if buf.len() < 4 {
        return None;
    }
    let size = i32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if size < 0 {
        return None;
    }
    Some(size as u32)
}

#[inline(always)]
fn parity_parse_frame(buf: &[u8]) -> Option<(&[u8], usize)> {
    let size = parity_peek_size(buf)?;
    let total = 4 + size as usize;
    if buf.len() < total {
        return None;
    }
    Some((&buf[4..total], total))
}

#[inline(always)]
fn parity_parse_header(payload: &[u8]) -> Option<(ParityHeader<'_>, usize)> {
    if payload.len() < 10 {
        return None;
    }
    let api_key = i16::from_be_bytes([payload[0], payload[1]]);
    let api_version = i16::from_be_bytes([payload[2], payload[3]]);
    let correlation_id = i32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let len = i16::from_be_bytes([payload[8], payload[9]]);
    let (client_id, body_offset) = if len == -1 {
        (None, 10)
    } else if len >= 0 {
        let len = len as usize;
        if payload.len() < 10 + len {
            return None;
        }
        (Some(&payload[10..10 + len]), 10 + len)
    } else {
        return None;
    };
    Some((
        ParityHeader {
            api_key,
            api_version,
            correlation_id,
            client_id,
        },
        body_offset,
    ))
}

fn make_request(api_key: i16, client_id: &[u8], body_len: usize) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&api_key.to_be_bytes());
    payload.extend_from_slice(&11i16.to_be_bytes()); // api_version
    payload.extend_from_slice(&42i32.to_be_bytes()); // correlation_id
    payload.extend_from_slice(&(client_id.len() as i16).to_be_bytes());
    payload.extend_from_slice(client_id);
    payload.extend_from_slice(&vec![0xAB; body_len]);

    let mut frame = Vec::new();
    frame.extend_from_slice(&(payload.len() as i32).to_be_bytes());
    frame.extend_from_slice(&payload);
    frame
}

fn bench_peek_size(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("kafka_peek_size");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_request(0, b"client-1", 64);
    group.throughput(Throughput::Bytes(4));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let size = proxima_peek_size(std::hint::black_box(&buf[..])).unwrap();
            std::hint::black_box(size);
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let size = parity_peek_size(std::hint::black_box(&buf[..])).unwrap();
            std::hint::black_box(size);
        });
    });
    group.finish();
}

fn bench_frame_parse(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("kafka_frame_parse");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_request(0, b"client-1", 64);
    group.throughput(Throughput::Bytes(buf.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let (payload, used) = proxima_parse_frame(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((payload, used));
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let (payload, used) = parity_parse_frame(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((payload, used));
        });
    });
    group.finish();
}

fn bench_header_parse(criterion: &mut Criterion) {
    use bytes::Bytes;
    use kafka_protocol::messages::RequestHeader;
    use kafka_protocol::protocol::Decodable;

    let mut group = criterion.benchmark_group("kafka_header_parse");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_request(0, b"client-1", 64);
    let payload = &buf[4..];
    group.throughput(Throughput::Bytes(payload.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let (header, offset) = proxima_parse_header(std::hint::black_box(payload)).unwrap();
            std::hint::black_box((header, offset));
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let (header, offset) = parity_parse_header(std::hint::black_box(payload)).unwrap();
            std::hint::black_box((header, offset));
        });
    });
    // header_version=1 matches `make_request` wire layout (i16 client_id
    // length, no tagged-fields varint). Each iteration must re-clone the
    // Bytes since decode advances the cursor.
    group.bench_function("kafka_protocol", |bencher| {
        let payload_bytes = Bytes::copy_from_slice(payload);
        bencher.iter(|| {
            let mut cursor = std::hint::black_box(payload_bytes.clone());
            let header = RequestHeader::decode(&mut cursor, 1).expect("kafka_protocol decode");
            std::hint::black_box(header);
        });
    });
    group.finish();
}

mod job {
    use std::time::Duration;

    use bytes::{Bytes, BytesMut};
    use criterion::Criterion;
    use kafka_protocol::messages::{
        BrokerId, TopicName, fetch_request as kfr, fetch_response as kfs, produce_request as kpr,
        produce_response as kps,
    };
    use kafka_protocol::protocol::{Decodable, Encodable, StrBytes};
    use proxima_kafka::wire::{decode_request, decode_response};
    use proxima_kafka::{
        ApiKey, FetchPartitionData, FetchPartitionResult, FetchRequest, FetchResponse,
        FetchTopicData, FetchTopicResult, ProducePartitionData, ProducePartitionResult,
        ProduceRequest, ProduceResponse, ProduceTopicData, ProduceTopicResult, RequestBody,
        ResponseBody,
    };

    const TOPIC: &str = "orders";
    const RECORDS: &[u8] = b"hello-kafka";
    const PROXIMA_VERSION: i16 = 0;
    const KP_PRODUCE_VERSION: i16 = 3;
    const KP_FETCH_VERSION: i16 = 4;

    type ProduceAsk = (i16, i32, String, i32, Vec<u8>);
    type ProduceAnswer = (String, i32, i16, i64);
    type FetchAsk = (i32, i32, String, i32, i64, i32);
    type FetchAnswer = (String, i32, i16, i64, Vec<u8>);

    fn kp_topic() -> TopicName {
        TopicName(StrBytes::from_static_str(TOPIC))
    }

    fn proxima_produce_request() -> Vec<u8> {
        RequestBody::Produce(ProduceRequest {
            acks: 1,
            timeout_ms: 100,
            topics: vec![ProduceTopicData {
                topic: TOPIC.to_string(),
                partitions: vec![ProducePartitionData {
                    partition: 0,
                    record_set: Bytes::from_static(RECORDS),
                }],
            }],
        })
        .encode()
    }

    fn kp_produce_request() -> BytesMut {
        let partition = kpr::PartitionProduceData::default()
            .with_index(0)
            .with_records(Some(Bytes::from_static(RECORDS)));
        let topic = kpr::TopicProduceData::default()
            .with_name(kp_topic())
            .with_partition_data(vec![partition]);
        let request = kpr::ProduceRequest::default()
            .with_acks(1)
            .with_timeout_ms(100)
            .with_topic_data(vec![topic]);
        let mut out = BytesMut::new();
        request.encode(&mut out, KP_PRODUCE_VERSION).expect("kafka_protocol encode");
        out
    }

    fn proxima_produce_reply_bytes() -> Vec<u8> {
        ResponseBody::Produce(ProduceResponse {
            topics: vec![ProduceTopicResult {
                topic: TOPIC.to_string(),
                partitions: vec![ProducePartitionResult { partition: 0, error_code: 0, base_offset: 42 }],
            }],
        })
        .encode()
    }

    fn kp_produce_reply_bytes() -> Bytes {
        let partition = kps::PartitionProduceResponse::default()
            .with_index(0)
            .with_error_code(0)
            .with_base_offset(42);
        let topic = kps::TopicProduceResponse::default()
            .with_name(kp_topic())
            .with_partition_responses(vec![partition]);
        let reply = kps::ProduceResponse::default().with_responses(vec![topic]);
        let mut out = BytesMut::new();
        reply.encode(&mut out, KP_PRODUCE_VERSION).expect("kafka_protocol encode");
        out.freeze()
    }

    fn proxima_produce_reply(body: &[u8]) -> ProduceAnswer {
        let Ok(ResponseBody::Produce(reply)) = decode_response(ApiKey::Produce.to_i16(), body) else {
            panic!("not a produce reply");
        };
        let topic = &reply.topics[0];
        let partition = &topic.partitions[0];
        (topic.topic.clone(), partition.partition, partition.error_code, partition.base_offset)
    }

    fn kp_produce_reply(body: &Bytes) -> ProduceAnswer {
        let mut cursor = body.clone();
        let reply = kps::ProduceResponse::decode(&mut cursor, KP_PRODUCE_VERSION).expect("decode");
        let topic = &reply.responses[0];
        let partition = &topic.partition_responses[0];
        (topic.name.as_str().to_string(), partition.index, partition.error_code, partition.base_offset)
    }

    fn proxima_produce_ask(body: &[u8]) -> ProduceAsk {
        let Ok(RequestBody::Produce(request)) = decode_request(ApiKey::Produce.to_i16(), PROXIMA_VERSION, body)
        else {
            panic!("not a produce request");
        };
        let topic = &request.topics[0];
        let partition = &topic.partitions[0];
        (request.acks, request.timeout_ms, topic.topic.clone(), partition.partition, partition.record_set.to_vec())
    }

    fn kp_produce_ask(body: &[u8]) -> ProduceAsk {
        let mut cursor = Bytes::copy_from_slice(body);
        let request = kpr::ProduceRequest::decode(&mut cursor, KP_PRODUCE_VERSION).expect("decode");
        let topic = &request.topic_data[0];
        let partition = &topic.partition_data[0];
        let records = partition.records.as_ref().map(|bytes| bytes.to_vec()).unwrap_or_default();
        (request.acks, request.timeout_ms, topic.name.as_str().to_string(), partition.index, records)
    }

    fn proxima_fetch_request() -> Vec<u8> {
        RequestBody::Fetch(FetchRequest {
            replica_id: -1,
            max_wait_ms: 100,
            min_bytes: 1,
            topics: vec![FetchTopicData {
                topic: TOPIC.to_string(),
                partitions: vec![FetchPartitionData { partition: 0, fetch_offset: 7, max_bytes: 1_048_576 }],
            }],
        })
        .encode()
    }

    fn kp_fetch_request() -> BytesMut {
        let partition = kfr::FetchPartition::default()
            .with_partition(0)
            .with_fetch_offset(7)
            .with_partition_max_bytes(1_048_576);
        let topic = kfr::FetchTopic::default().with_topic(kp_topic()).with_partitions(vec![partition]);
        let request = kfr::FetchRequest::default()
            .with_replica_id(BrokerId(-1))
            .with_max_wait_ms(100)
            .with_min_bytes(1)
            .with_max_bytes(1_048_576)
            .with_topics(vec![topic]);
        let mut out = BytesMut::new();
        request.encode(&mut out, KP_FETCH_VERSION).expect("kafka_protocol encode");
        out
    }

    fn proxima_fetch_reply_bytes() -> Vec<u8> {
        ResponseBody::Fetch(FetchResponse {
            topics: vec![FetchTopicResult {
                topic: TOPIC.to_string(),
                partitions: vec![FetchPartitionResult {
                    partition: 0,
                    error_code: 0,
                    high_watermark: 8,
                    record_set: Bytes::from_static(RECORDS),
                }],
            }],
        })
        .encode()
    }

    fn kp_fetch_reply_bytes() -> Bytes {
        let partition = kfs::PartitionData::default()
            .with_partition_index(0)
            .with_error_code(0)
            .with_high_watermark(8)
            .with_records(Some(Bytes::from_static(RECORDS)));
        let topic = kfs::FetchableTopicResponse::default()
            .with_topic(kp_topic())
            .with_partitions(vec![partition]);
        let reply = kfs::FetchResponse::default().with_responses(vec![topic]);
        let mut out = BytesMut::new();
        reply.encode(&mut out, KP_FETCH_VERSION).expect("kafka_protocol encode");
        out.freeze()
    }

    fn proxima_fetch_reply(body: &[u8]) -> FetchAnswer {
        let Ok(ResponseBody::Fetch(reply)) = decode_response(ApiKey::Fetch.to_i16(), body) else {
            panic!("not a fetch reply");
        };
        let topic = &reply.topics[0];
        let partition = &topic.partitions[0];
        (
            topic.topic.clone(),
            partition.partition,
            partition.error_code,
            partition.high_watermark,
            partition.record_set.to_vec(),
        )
    }

    fn kp_fetch_reply(body: &Bytes) -> FetchAnswer {
        let mut cursor = body.clone();
        let reply = kfs::FetchResponse::decode(&mut cursor, KP_FETCH_VERSION).expect("decode");
        let topic = &reply.responses[0];
        let partition = &topic.partitions[0];
        let records = partition.records.as_ref().map(|bytes| bytes.to_vec()).unwrap_or_default();
        (
            topic.topic.as_str().to_string(),
            partition.partition_index,
            partition.error_code,
            partition.high_watermark,
            records,
        )
    }

    fn proxima_fetch_ask(body: &[u8]) -> FetchAsk {
        let Ok(RequestBody::Fetch(request)) = decode_request(ApiKey::Fetch.to_i16(), PROXIMA_VERSION, body)
        else {
            panic!("not a fetch request");
        };
        let topic = &request.topics[0];
        let partition = &topic.partitions[0];
        (
            request.max_wait_ms,
            request.min_bytes,
            topic.topic.clone(),
            partition.partition,
            partition.fetch_offset,
            partition.max_bytes,
        )
    }

    fn kp_fetch_ask(body: &[u8]) -> FetchAsk {
        let mut cursor = Bytes::copy_from_slice(body);
        let request = kfr::FetchRequest::decode(&mut cursor, KP_FETCH_VERSION).expect("decode");
        let topic = &request.topics[0];
        let partition = &topic.partitions[0];
        (
            request.max_wait_ms,
            request.min_bytes,
            topic.topic.as_str().to_string(),
            partition.partition,
            partition.fetch_offset,
            partition.partition_max_bytes,
        )
    }

    // times encoding one PRODUCE request and decoding its canned reply; each codec at the lowest version it speaks
    pub fn bench_produce(criterion: &mut Criterion) {
        let proxima_reply = proxima_produce_reply_bytes();
        let kp_reply = kp_produce_reply_bytes();
        assert_eq!(proxima_produce_ask(&proxima_produce_request()), kp_produce_ask(&kp_produce_request()));
        assert_eq!(proxima_produce_reply(&proxima_reply), kp_produce_reply(&kp_reply));
        let mut group = criterion.benchmark_group("kafka_job_produce-a-message");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| {
                let request = proxima_produce_request();
                let reply = proxima_produce_reply(std::hint::black_box(&proxima_reply));
                std::hint::black_box((request, reply));
            });
        });
        group.bench_function("kafka_protocol", |bencher| {
            bencher.iter(|| {
                let request = kp_produce_request();
                let reply = kp_produce_reply(std::hint::black_box(&kp_reply));
                std::hint::black_box((request, reply));
            });
        });
        group.finish();
    }

    // times encoding one FETCH request and decoding its canned reply to records; each codec at the lowest version it speaks
    pub fn bench_fetch(criterion: &mut Criterion) {
        let proxima_reply = proxima_fetch_reply_bytes();
        let kp_reply = kp_fetch_reply_bytes();
        assert_eq!(proxima_fetch_ask(&proxima_fetch_request()), kp_fetch_ask(&kp_fetch_request()));
        assert_eq!(proxima_fetch_reply(&proxima_reply), kp_fetch_reply(&kp_reply));
        let mut group = criterion.benchmark_group("kafka_job_consume-messages");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| {
                let request = proxima_fetch_request();
                let reply = proxima_fetch_reply(std::hint::black_box(&proxima_reply));
                std::hint::black_box((request, reply));
            });
        });
        group.bench_function("kafka_protocol", |bencher| {
            bencher.iter(|| {
                let request = kp_fetch_request();
                let reply = kp_fetch_reply(std::hint::black_box(&kp_reply));
                std::hint::black_box((request, reply));
            });
        });
        group.finish();
    }
}

criterion_group!(
    benches,
    bench_peek_size,
    bench_frame_parse,
    bench_header_parse,
    job::bench_produce,
    job::bench_fetch
);
criterion_main!(benches);
