#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::type_complexity,
    clippy::useless_vec,
    clippy::needless_range_loop,
    clippy::default_constructed_unit_structs
)]

//! P3 — AMQP 0-9-1 frame parser bench. Apples-to-apples vs an
//! inline hand-rolled parity baseline. Three workloads:
//! method (small), body (larger payload), heartbeat (zero body).
//!
//! incumbents (versions pinned in Cargo.toml):
//!   - amq-protocol 7 — full AMQP 0-9-1 codec with per-method typed
//!     decoders. Design point is owned typed Method enums for use in a
//!     full AMQP client/broker.
//!
//! groups (and design-favors per workload):
//!   - amqp_method                 design-favors: proxima  (parity vs borrowed)
//!   - amqp_body                   design-favors: proxima  (parity vs borrowed)
//!   - amqp_heartbeat              design-favors: proxima  (parity vs borrowed)
//!   - amqp_real / amqp_workload   design-favors: incumbent (where present)

use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};

use proxima_protocols::amqp::{FRAME_END, Frame as ProximaFrame, parse_frame as proxima_parse};

#[allow(dead_code)]
enum ParityFrame<'a> {
    Method {
        channel: u16,
        class_id: u16,
        method_id: u16,
        args: &'a [u8],
    },
    Header {
        channel: u16,
        class_id: u16,
        weight: u16,
        body_size: u64,
        properties: &'a [u8],
    },
    Body {
        channel: u16,
        payload: &'a [u8],
    },
    Heartbeat {
        channel: u16,
    },
}

fn parity_parse(buf: &[u8]) -> Option<(ParityFrame<'_>, usize)> {
    if buf.len() < 7 {
        return None;
    }
    let frame_type = buf[0];
    let channel = u16::from_be_bytes([buf[1], buf[2]]);
    let size = u32::from_be_bytes([buf[3], buf[4], buf[5], buf[6]]);
    let payload_start = 7;
    let payload_end = payload_start + size as usize;
    let total = payload_end + 1;
    if buf.len() < total {
        return None;
    }
    if buf[payload_end] != 0xCE {
        return None;
    }
    let payload = &buf[payload_start..payload_end];

    let frame = match frame_type {
        1 => {
            if payload.len() < 4 {
                return None;
            }
            ParityFrame::Method {
                channel,
                class_id: u16::from_be_bytes([payload[0], payload[1]]),
                method_id: u16::from_be_bytes([payload[2], payload[3]]),
                args: &payload[4..],
            }
        }
        2 => {
            if payload.len() < 12 {
                return None;
            }
            ParityFrame::Header {
                channel,
                class_id: u16::from_be_bytes([payload[0], payload[1]]),
                weight: u16::from_be_bytes([payload[2], payload[3]]),
                body_size: u64::from_be_bytes([
                    payload[4],
                    payload[5],
                    payload[6],
                    payload[7],
                    payload[8],
                    payload[9],
                    payload[10],
                    payload[11],
                ]),
                properties: &payload[12..],
            }
        }
        3 => ParityFrame::Body { channel, payload },
        8 => ParityFrame::Heartbeat { channel },
        _ => return None,
    };
    Some((frame, total))
}

fn make_frame(frame_type: u8, channel: u16, payload: &[u8]) -> Vec<u8> {
    let mut buf = vec![frame_type];
    buf.extend_from_slice(&channel.to_be_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    buf.extend_from_slice(payload);
    buf.push(FRAME_END);
    buf
}

fn make_method_frame() -> Vec<u8> {
    // connection.close-ok: class_id=10, method_id=51, no args.
    // Picked because amq-protocol validates per-method arg shape and
    // close-ok has zero args, so the test buffer doesn't depend on
    // the full AMQP type-coder being implemented in the test setup.
    let mut payload = Vec::new();
    payload.extend_from_slice(&10u16.to_be_bytes());
    payload.extend_from_slice(&51u16.to_be_bytes());
    make_frame(1, 1, &payload)
}

fn make_body_frame() -> Vec<u8> {
    make_frame(3, 1, &[0xAB; 256])
}

fn make_heartbeat_frame() -> Vec<u8> {
    make_frame(8, 0, &[])
}

fn bench_method(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("amqp_method");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_method_frame();
    group.throughput(Throughput::Bytes(buf.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let (frame, used) = parity_parse(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.finish();
}

fn bench_body(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("amqp_body");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_body_frame();
    group.throughput(Throughput::Bytes(buf.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&buf)).unwrap();
            match frame {
                ProximaFrame::Body { payload, .. } => std::hint::black_box(payload),
                _ => unreachable!(),
            };
            std::hint::black_box(used);
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let (frame, used) = parity_parse(std::hint::black_box(&buf)).unwrap();
            match frame {
                ParityFrame::Body { payload, .. } => std::hint::black_box(payload),
                _ => unreachable!(),
            };
            std::hint::black_box(used);
        });
    });
    group.finish();
}

fn bench_heartbeat(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("amqp_heartbeat");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_heartbeat_frame();
    group.throughput(Throughput::Bytes(buf.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.bench_function("parity", |bencher| {
        bencher.iter(|| {
            let (frame, used) = parity_parse(std::hint::black_box(&buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.finish();
}

fn bench_real_amq_protocol(criterion: &mut Criterion) {
    // Real-crate comparison: `amq-protocol::frame::parse_frame`.
    // amq-protocol is the production Rust AMQP 0-9-1 wire codec used
    // by lapin and others. Scope-mismatched — amq-protocol parses
    // method args / properties into typed enums while proxima leaves
    // them as borrowed slices. The comparison is honest with that
    // caveat called out.
    use amq_protocol::frame::parse_frame as real_parse_frame;
    let mut group = criterion.benchmark_group("amqp_real");
    group.measurement_time(Duration::from_secs(2));
    let method_buf = make_method_frame();
    let body_buf = make_body_frame();
    let heartbeat_buf = make_heartbeat_frame();
    group.bench_function("proxima_method", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&method_buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.bench_function("amq_protocol_method", |bencher| {
        bencher.iter(|| {
            let (_remaining, frame) = real_parse_frame(std::hint::black_box(&method_buf[..]))
                .expect("amq_protocol parse");
            std::hint::black_box(frame);
        });
    });
    group.bench_function("proxima_body", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&body_buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.bench_function("amq_protocol_body", |bencher| {
        bencher.iter(|| {
            let (_remaining, frame) =
                real_parse_frame(std::hint::black_box(&body_buf[..])).expect("amq_protocol parse");
            std::hint::black_box(frame);
        });
    });
    group.bench_function("proxima_heartbeat", |bencher| {
        bencher.iter(|| {
            let (frame, used) = proxima_parse(std::hint::black_box(&heartbeat_buf)).unwrap();
            std::hint::black_box((frame, used));
        });
    });
    group.bench_function("amq_protocol_heartbeat", |bencher| {
        bencher.iter(|| {
            let (_remaining, frame) = real_parse_frame(std::hint::black_box(&heartbeat_buf[..]))
                .expect("amq_protocol parse");
            std::hint::black_box(frame);
        });
    });
    group.finish();
}

// Workload bench: feature-parity comparison
//
// Workload: given an AMQP method frame, classify it by AMQP class_id
// (connection=10 / channel=20 / exchange=40 / queue=50 / basic=60 /
// tx=90 / confirm=85). Routing use case: deliver to the
// right broker subsystem. Both arms take `&[u8]` in, return
// `Option<u8>` (class category 0-6).
//
// Both impls fully parse the frame. Difference is output ownership:
// proxima borrows class_id from a u16 read; amq-protocol decodes
// the typed AMQPFrame enum with per-method args via nom.

fn classify_class_id(class_id: u16) -> Option<u8> {
    match class_id {
        10 => Some(0), // connection
        20 => Some(1), // channel
        40 => Some(2), // exchange
        50 => Some(3), // queue
        60 => Some(4), // basic
        85 => Some(5), // confirm
        90 => Some(6), // tx
        _ => None,
    }
}

fn workload_classify_method_proxima(buf: &[u8]) -> Option<u8> {
    let (frame, _) = proxima_parse(buf).ok()?;
    match frame {
        ProximaFrame::Method { class_id, .. } => classify_class_id(class_id),
        _ => None,
    }
}

fn workload_classify_method_amq(buf: &[u8]) -> Option<u8> {
    use amq_protocol::frame::AMQPFrame;
    let (_remaining, frame) = amq_protocol::frame::parse_frame(buf).ok()?;
    let class_id = match frame {
        AMQPFrame::Method(_channel, class_method) => {
            // class_method is amq_protocol_types::AMQPClass
            // — get its class id via the helper.
            class_method.get_amqp_class_id()
        }
        _ => return None,
    };
    classify_class_id(class_id)
}

fn bench_workload_classify_method(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("amqp_workload_classify_method");
    group.measurement_time(Duration::from_secs(2));
    let buf = make_method_frame();
    let a = workload_classify_method_proxima(&buf);
    let b = workload_classify_method_amq(&buf);
    assert_eq!(a, b, "workload mismatch: proxima={a:?}, amq={b:?}");
    group.throughput(Throughput::Bytes(buf.len() as u64));
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| {
            let r = workload_classify_method_proxima(std::hint::black_box(&buf));
            std::hint::black_box(r);
        });
    });
    group.bench_function("amq_protocol", |bencher| {
        bencher.iter(|| {
            let r = workload_classify_method_amq(std::hint::black_box(&buf));
            std::hint::black_box(r);
        });
    });
    group.finish();
}

mod job {
    use std::time::Duration;

    use amq_protocol::frame::{AMQPContentHeader, AMQPFrame, WriteContext, gen_frame};
    use amq_protocol::protocol::{AMQPClass, basic};
    use criterion::Criterion;
    use proxima_amqp::frame::{encode_body_frames, encode_header_frame, encode_method_frame};
    use proxima_amqp::method::{Method, decode};
    use proxima_protocols::amqp::{Frame, parse_frame};

    const CHANNEL: u16 = 1;
    const BASIC_CLASS: u16 = 60;
    const FRAME_MAX: usize = 131_072;
    const EXCHANGE: &str = "";
    const ROUTING_KEY: &str = "orders";
    const BODY: &[u8] = b"hello-amqp";

    fn proxima_publish(out: &mut Vec<u8>, body: &[u8]) {
        out.clear();
        let method = Method::BasicPublish {
            exchange: EXCHANGE.as_bytes().to_vec(),
            routing_key: ROUTING_KEY.as_bytes().to_vec(),
            mandatory: false,
            immediate: false,
        };
        encode_method_frame(out, CHANNEL, &method);
        encode_header_frame(out, CHANNEL, BASIC_CLASS, body.len() as u64, &[0, 0]);
        encode_body_frames(out, CHANNEL, body, FRAME_MAX);
    }

    fn amq_frames_bytes(frames: &[AMQPFrame]) -> Vec<u8> {
        let mut out = Vec::new();
        for frame in frames {
            let ctx = gen_frame(frame)(WriteContext::from(Vec::new())).expect("amq encode");
            out.extend_from_slice(&ctx.write);
        }
        out
    }

    fn amq_publish_frames(body: &[u8]) -> [AMQPFrame; 3] {
        let publish = basic::Publish {
            exchange: EXCHANGE.into(),
            routing_key: ROUTING_KEY.into(),
            mandatory: false,
            immediate: false,
        };
        let header = AMQPContentHeader {
            class_id: BASIC_CLASS,
            body_size: body.len() as u64,
            properties: basic::AMQPProperties::default(),
        };
        [
            AMQPFrame::Method(CHANNEL, AMQPClass::Basic(basic::AMQPMethod::Publish(publish))),
            AMQPFrame::Header(CHANNEL, BASIC_CLASS, Box::new(header)),
            AMQPFrame::Body(CHANNEL, body.to_vec()),
        ]
    }

    fn amq_publish(frames: &[AMQPFrame], out: &mut Vec<u8>) {
        out.clear();
        for frame in frames {
            let ctx = gen_frame(frame)(WriteContext::from(std::mem::take(out))).expect("encode");
            *out = ctx.write;
        }
    }

    fn amq_deliver_frames(body: &[u8]) -> [AMQPFrame; 3] {
        let deliver = basic::Deliver {
            consumer_tag: "ctag".into(),
            delivery_tag: 1,
            redelivered: false,
            exchange: EXCHANGE.into(),
            routing_key: ROUTING_KEY.into(),
        };
        let mut frames = amq_publish_frames(body);
        frames[0] = AMQPFrame::Method(CHANNEL, AMQPClass::Basic(basic::AMQPMethod::Deliver(deliver)));
        frames
    }

    fn proxima_deliver_bytes(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let method = Method::BasicDeliver {
            consumer_tag: b"ctag".to_vec(),
            delivery_tag: 1,
            redelivered: false,
            exchange: EXCHANGE.as_bytes().to_vec(),
            routing_key: ROUTING_KEY.as_bytes().to_vec(),
        };
        encode_method_frame(&mut out, CHANNEL, &method);
        encode_header_frame(&mut out, CHANNEL, BASIC_CLASS, body.len() as u64, &[0, 0]);
        encode_body_frames(&mut out, CHANNEL, body, FRAME_MAX);
        out
    }

    fn proxima_receive(buf: &[u8]) -> (Vec<u8>, Vec<u8>, &[u8]) {
        let (method, used) = parse_frame(buf).expect("method frame");
        let Frame::Method { class_id, method_id, args, .. } = method else {
            panic!("first frame is not a method");
        };
        let Ok(Method::BasicDeliver { exchange, routing_key, .. }) = decode(class_id, method_id, args)
        else {
            panic!("not basic.deliver");
        };
        let (_header, header_used) = parse_frame(&buf[used..]).expect("header frame");
        let (body, _) = parse_frame(&buf[used + header_used..]).expect("body frame");
        let Frame::Body { payload, .. } = body else {
            panic!("third frame is not a body");
        };
        (exchange, routing_key, payload)
    }

    fn amq_receive(buf: &[u8]) -> (String, String, Vec<u8>) {
        let (rest, method) = amq_protocol::frame::parse_frame(buf).expect("method frame");
        let AMQPFrame::Method(_, AMQPClass::Basic(basic::AMQPMethod::Deliver(deliver))) = method else {
            panic!("not basic.deliver");
        };
        let (rest, _header) = amq_protocol::frame::parse_frame(rest).expect("header frame");
        let (_, body) = amq_protocol::frame::parse_frame(rest).expect("body frame");
        let AMQPFrame::Body(_, payload) = body else {
            panic!("third frame is not a body");
        };
        (deliver.exchange.to_string(), deliver.routing_key.to_string(), payload)
    }

    // times encoding one basic.publish (method + content header + body frames)
    pub fn bench_publish(criterion: &mut Criterion) {
        let frames = amq_publish_frames(BODY);
        let mut proxima_out = Vec::with_capacity(128);
        let mut amq_out = Vec::with_capacity(128);
        proxima_publish(&mut proxima_out, BODY);
        amq_publish(&frames, &mut amq_out);
        assert_eq!(proxima_out, amq_out, "publish bytes differ");
        assert_eq!(proxima_out, amq_frames_bytes(&frames));
        let mut group = criterion.benchmark_group("amqp_job_publish-a-message");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| {
                proxima_publish(&mut proxima_out, std::hint::black_box(BODY));
                std::hint::black_box(&proxima_out);
            });
        });
        group.bench_function("amq_protocol", |bencher| {
            bencher.iter(|| {
                amq_publish(std::hint::black_box(&frames), &mut amq_out);
                std::hint::black_box(&amq_out);
            });
        });
        group.finish();
    }

    // times decoding basic.deliver + content header + body into exchange, routing key, body
    pub fn bench_receive(criterion: &mut Criterion) {
        let buf = proxima_deliver_bytes(BODY);
        assert_eq!(buf, amq_frames_bytes(&amq_deliver_frames(BODY)), "deliver bytes differ");
        let (p_exchange, p_key, p_body) = proxima_receive(&buf);
        let (a_exchange, a_key, a_body) = amq_receive(&buf);
        assert_eq!(p_exchange, a_exchange.as_bytes());
        assert_eq!(p_key, a_key.as_bytes());
        assert_eq!(p_body, a_body.as_slice());
        assert_eq!((p_key.as_slice(), p_body), (ROUTING_KEY.as_bytes(), BODY));
        let mut group = criterion.benchmark_group("amqp_job_receive-messages");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| std::hint::black_box(proxima_receive(std::hint::black_box(&buf))));
        });
        group.bench_function("amq_protocol", |bencher| {
            bencher.iter(|| std::hint::black_box(amq_receive(std::hint::black_box(&buf))));
        });
        group.finish();
    }
}

criterion_group!(
    benches,
    bench_method,
    bench_body,
    bench_heartbeat,
    bench_real_amq_protocol,
    bench_workload_classify_method,
    job::bench_publish,
    job::bench_receive
);
criterion_main!(benches);
