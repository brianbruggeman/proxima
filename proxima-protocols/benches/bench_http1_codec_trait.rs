#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::type_complexity,
    clippy::useless_vec,
    clippy::needless_range_loop,
    clippy::default_constructed_unit_structs
)]

//! C3 of the codec-trait initiative — proxima-h1-codec.
//!
//! Three arms on the same HTTP/1.1 request head + body sweep:
//!
//! - `concrete_decode` — `proxima_protocols::http1_codec::h1::parse_head` (the
//!   workspace's established hot path; wraps httparse internally).
//! - `trait_decode` — `H1RequestCodec::parse_frame` (the new
//!   FrameCodec-routed path).
//! - `httparse_decode` — direct `httparse::Request::parse` — the
//!   incumbent's home turf (parse a request head into a borrowed
//!   slice of headers). Apples-to-apples scope: parse head, no body
//!   decoder.
//!
//! Payload sizes simulate realistic shapes:
//! - small: 256 B head (~6 headers, /path)
//! - typical: 4 KiB head (~30 headers, /v1/messages-shaped path)
//! - large: 16 KiB head (~80 headers, edge case)

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use proxima_codec::FrameCodec;
use proxima_protocols::http1_codec::{H1RequestCodec, h1::parse_head as concrete_parse};

fn build_request_head(header_count: usize) -> Vec<u8> {
    let mut buf = String::new();
    buf.push_str("POST /v1/messages HTTP/1.1\r\n");
    for index in 0..header_count {
        buf.push_str(&format!(
            "x-proxima-h{index:03}: value-padded-to-bench-width-{index:03}\r\n"
        ));
    }
    buf.push_str("\r\n");
    buf.into_bytes()
}

fn bench_decode(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("h1_codec_trait_decode");
    group.measurement_time(Duration::from_secs(5));
    for &header_count in &[6usize, 30, 80] {
        let bytes = build_request_head(header_count);
        group.throughput(Throughput::Bytes(bytes.len() as u64));

        group.bench_with_input(
            BenchmarkId::new("concrete", header_count),
            &bytes,
            |bencher, buf| {
                bencher.iter(|| {
                    let outcome = concrete_parse(std::hint::black_box(buf)).unwrap();
                    std::hint::black_box(outcome);
                });
            },
        );

        let codec = H1RequestCodec;
        group.bench_with_input(
            BenchmarkId::new("trait", header_count),
            &bytes,
            |bencher, buf| {
                bencher.iter(|| {
                    let (head, consumed) = codec.parse_frame(std::hint::black_box(buf)).unwrap();
                    std::hint::black_box((head.headers.len(), consumed));
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("httparse", header_count),
            &bytes,
            |bencher, buf| {
                bencher.iter(|| {
                    let mut headers = [httparse::EMPTY_HEADER; 128];
                    let mut request = httparse::Request::new(&mut headers);
                    let status = request.parse(std::hint::black_box(buf)).unwrap();
                    std::hint::black_box(status);
                });
            },
        );
    }
    group.finish();
}

mod job {
    use std::io::Write;
    use std::time::Duration;

    use criterion::Criterion;
    use proxima_protocols::http1_codec::h1::{ParseError, ParserLimits, parse_head_with_limits};
    use proxima_protocols::http1_codec::h1_body::BodyFraming;
    use proxima_protocols::http1_codec::h1_connection::{Connection, Poll};

    const OVER_LIMIT_HEAD: &[u8] = b"GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\nC: 3\r\n\r\n";
    const HEADER_BUDGET: usize = 2;
    const GET_HEAD: &[u8] =
        b"GET /index.html HTTP/1.1\r\nHost: example.com\r\nUser-Agent: bench\r\nAccept: */*\r\n\r\n";
    const RESPONSE_BODY: &[u8] = b"ok";
    const EXPECTED_RESPONSE: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok";

    fn proxima_bound(head: &[u8]) -> Result<(), ParseError> {
        let limits = ParserLimits { max_headers: HEADER_BUDGET, ..ParserLimits::default() };
        parse_head_with_limits(head, limits).map(|_| ())
    }

    fn httparse_bound(head: &[u8]) -> Result<(), httparse::Error> {
        let mut slots = [httparse::EMPTY_HEADER; HEADER_BUDGET];
        httparse::Request::new(&mut slots).parse(head).map(|_| ())
    }

    fn proxima_serve(conn: &mut Connection, request: &[u8], out: &mut Vec<u8>) -> bool {
        conn.feed_bytes(request);
        assert_eq!(conn.poll().expect("poll"), Poll::RequestReady);
        std::hint::black_box((conn.method(), conn.path(), conn.body()));
        out.clear();
        let framing = BodyFraming::ContentLength(RESPONSE_BODY.len() as u64);
        let writer = conn.begin_response(200, "OK", &[], framing, out);
        writer.write_chunk(RESPONSE_BODY, out);
        writer.end_response(out);
        let keep_alive = conn.keep_alive();
        if keep_alive {
            conn.reset_for_next_request();
        }
        keep_alive
    }

    #[derive(Default)]
    struct HandFraming {
        buffer: Vec<u8>,
        start: usize,
    }

    fn content_length(headers: &[httparse::Header<'_>]) -> usize {
        let named = headers.iter().find(|header| header.name.eq_ignore_ascii_case("content-length"));
        named
            .and_then(|header| std::str::from_utf8(header.value).ok())
            .and_then(|digits| digits.trim().parse().ok())
            .unwrap_or(0)
    }

    fn wants_keep_alive(version: Option<u8>, headers: &[httparse::Header<'_>]) -> bool {
        let token = headers.iter().find(|header| header.name.eq_ignore_ascii_case("connection"));
        match (version, token) {
            (Some(1), Some(header)) => !header.value.eq_ignore_ascii_case(b"close"),
            (Some(1), None) => true,
            (_, Some(header)) => header.value.eq_ignore_ascii_case(b"keep-alive"),
            _ => false,
        }
    }

    impl HandFraming {
        fn serve(&mut self, request: &[u8], out: &mut Vec<u8>) -> bool {
            self.buffer.extend_from_slice(request);
            let mut slots = [httparse::EMPTY_HEADER; 64];
            let mut parsed = httparse::Request::new(&mut slots);
            let head_len = match parsed.parse(&self.buffer[self.start..]) {
                Ok(httparse::Status::Complete(head_len)) => head_len,
                other => panic!("incomplete head: {other:?}"),
            };
            std::hint::black_box((parsed.method, parsed.path));
            let body_len = content_length(parsed.headers);
            let keep_alive = wants_keep_alive(parsed.version, parsed.headers);
            out.clear();
            let length = RESPONSE_BODY.len();
            write!(out, "HTTP/1.1 200 OK\r\ncontent-length: {length}\r\n\r\n").expect("vec write");
            out.extend_from_slice(RESPONSE_BODY);
            if keep_alive {
                self.start += head_len + body_len;
                if self.start >= self.buffer.len() {
                    self.buffer.clear();
                    self.start = 0;
                }
            }
            keep_alive
        }
    }

    // times parsing one over-limit head down to the typed too-many-headers error
    pub fn bench_bound(criterion: &mut Criterion) {
        assert!(matches!(proxima_bound(OVER_LIMIT_HEAD), Err(ParseError::TooManyHeaders)));
        assert!(matches!(httparse_bound(OVER_LIMIT_HEAD), Err(httparse::Error::TooManyHeaders)));
        let mut group = criterion.benchmark_group("h1_job_bound-the-head");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| std::hint::black_box(proxima_bound(std::hint::black_box(OVER_LIMIT_HEAD))));
        });
        group.bench_function("httparse", |bencher| {
            bencher.iter(|| std::hint::black_box(httparse_bound(std::hint::black_box(OVER_LIMIT_HEAD))));
        });
        group.finish();
    }

    // times one GET head in and one 200 response out, with body framing and keep-alive reset, no socket
    pub fn bench_connection(criterion: &mut Criterion) {
        let mut conn = Connection::new();
        let mut hand = HandFraming::default();
        let (mut proxima_out, mut hand_out) = (Vec::new(), Vec::new());
        for _ in 0..2 {
            assert!(proxima_serve(&mut conn, GET_HEAD, &mut proxima_out));
            assert!(hand.serve(GET_HEAD, &mut hand_out));
            assert_eq!(proxima_out, EXPECTED_RESPONSE);
            assert_eq!(hand_out, EXPECTED_RESPONSE);
        }
        let mut group = criterion.benchmark_group("h1_job_parse-inside-a-connection");
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("proxima", |bencher| {
            bencher.iter(|| {
                let keep_alive = proxima_serve(&mut conn, std::hint::black_box(GET_HEAD), &mut proxima_out);
                std::hint::black_box((keep_alive, &proxima_out));
            });
        });
        group.bench_function("httparse_plus_hand_framing", |bencher| {
            bencher.iter(|| {
                let keep_alive = hand.serve(std::hint::black_box(GET_HEAD), &mut hand_out);
                std::hint::black_box((keep_alive, &hand_out));
            });
        });
        group.finish();
    }
}

criterion_group!(
    benches,
    bench_decode,
    job::bench_bound,
    job::bench_connection
);
criterion_main!(benches);
