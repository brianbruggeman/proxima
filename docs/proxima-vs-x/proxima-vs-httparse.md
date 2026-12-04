# proxima vs httparse

httparse is not an alternative to proxima's h1 codec. It is inside it. The
request-head and response-head parse in `proxima-protocols` calls
`httparse::Request::parse` and `httparse::Response::parse`. What proxima adds
is the resource budget, the body decoder, the response writer and the
connection state machine around it.

## Use it

Three jobs people use httparse for: parse a request head, bound it, and know what to build around it. httparse is a parser and nothing else, so the third job is about what proxima puts around the same call. The incumbent snippet is httparse's own documented example from the locked registry copy; proxima's snippets are its h1 parser's own tests, the connection state machine's doctest, and the codec bench that calls both parsers on the same bytes.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` or `//!` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is derived from the `cfg` gate or `required-features` of the file it cites.

### Where the front doors fit

proxima's universal `Client`, `Listener` and `App` sit above this layer, not beside it. [proxima-vs-axum.md](proxima-vs-axum.md) covers `App` (`src/app.rs:31`) and the HTTP listener against axum. The parse layer on this page is the sans-IO crate under them: bytes in, a borrowed head out, no socket. The doctest in the third job says so itself: "the socket is the caller's problem" (`proxima-protocols/src/http1_codec/h1_connection.rs:10-11`). httparse has no counterpart to `Client`, `Listener` or `App`; it is the parser, and the server around it is the caller's (upstream docs, not verified here).

### Parse a request head

httparse parses into a `Request` that borrows two things: the buffer, and a caller-provided slice of header slots. `parse` returns `Status::Partial` when the bytes stop mid-head, and the fields parsed so far are readable on the `Request`. This is httparse's own example, from the locked copy (`httparse` 1.10.1, `./Cargo.lock:2297-2298`):

```rust
let buf = b"GET /404 HTTP/1.1\r\nHost:";
let mut headers = [httparse::EMPTY_HEADER; 16];
let mut req = httparse::Request::new(&mut headers);
let res = req.parse(buf).unwrap();
if res.is_partial() {
    match req.path {
        Some(ref path) => {
            // check router for path.
            // /404 doesn't exist? we could stop parsing
        },
        None => {
            // must read more and parse again
        }
    }
}
```

Source: `Request` (`httparse-1.10.1/src/lib.rs:441-455`). The example is marked `no_run` upstream (`httparse-1.10.1/src/lib.rs:440`).

proxima's `parse_head` wraps that exact call, then converts the result into one typed `RequestHead` whose method, path and header slices point into your buffer, and an error enum in place of httparse's. `parse_head` returns a proxima `Status`, `Complete` or `Partial`, or a typed error (`proxima-protocols/src/http1_codec/h1.rs:229-231`). A complete head, and the proof that the slices borrow the input rather than copy it:

```rust
    let input: &[u8] = b"GET /hello HTTP/1.1\r\n\r\n";
    let (head, consumed) = complete(input);
    assert_eq!(head.method, b"GET");
    assert_eq!(head.path, b"/hello");
    assert_eq!(head.version, HttpVersion::Http11);
    assert!(head.headers.is_empty());
    assert_eq!(consumed, input.len());
    assert_eq!(head.method.as_ptr(), input[..3].as_ptr());
    assert_eq!(head.path.as_ptr(), input[4..10].as_ptr());
}
```

Source: `complete` (`proxima-protocols/src/http1_codec/h1.rs:369-378`), in the unit test `simple_get_borrows_method_and_path_into_input_buffer` (`proxima-protocols/src/http1_codec/h1.rs:367-378`); `complete` is the helper at `proxima-protocols/src/http1_codec/h1.rs:360-365`. A partial head, and the bytes that follow a complete one:

```rust
fn partial_input_returns_partial_status_with_no_error() {
    let input: &[u8] = b"GET /hello HT";
    let status = parse_head(input).expect("parse");
    assert!(matches!(status, Status::Partial));
}

#[test]
fn body_bytes_after_consumed_marker_are_left_untouched() {
    let input: &[u8] = b"GET / HTTP/1.1\r\n\r\nBODYBYTES";
    let (_head, consumed) = complete(input);
    assert_eq!(&input[consumed..], b"BODYBYTES");
}
```

Source: `status` (`proxima-protocols/src/http1_codec/h1.rs:406-417`): the first test is the partial head, the second reads `consumed` and shows the body bytes left untouched. Run: `cargo test -p proxima-protocols --features http1_codec-alloc --lib simple_get_borrows_method_and_path_into_input_buffer`, and the same line with `partial_input_returns_partial_status_with_no_error` or `body_bytes_after_consumed_marker_are_left_untouched`. The tests are gated on `all(test, feature = "http1_codec-alloc")` (`proxima-protocols/src/http1_codec/h1.rs:355`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h1_codec_trait_decode/concrete/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 6 headers, to a borrowed head; no body, no socket | 198.05 ns | 182.85 ns | 1.08 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/concrete/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 30 headers, to a borrowed head; no body, no socket | 570.23 ns | 522.22 ns | 1.09 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/concrete/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 80 headers, to a borrowed head; no body, no socket | 1.3398 µs | 1.2366 µs | 1.08 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Both arms parse the same `POST` head bytes (6, 30 or 80 headers) in one process, no socket. The `httparse` arm is the crate itself and the bench calls it its home turf (`proxima-protocols/benches/bench_http1_codec_trait.rs:19-22`). The proxima arm is the concrete `parse_head`, which the first code block calls with a head buffer; the trait path is in the last job.

What proxima adds or lacks for this job:

- Adds: a typed head. `head.method`, `head.path` and `head.version` are read directly, and `head.header("content-length")` looks a header up case-insensitively (`proxima-protocols/src/http1_codec/h1.rs:396-403`).
- Adds: malformed input maps to typed errors, for example `ParseError::BadVersion` for `HTTP/2.0` (`proxima-protocols/src/http1_codec/h1.rs:419-432`).
- Lacks: a streaming partial view. httparse leaves the parsed fields on the `Request` when the head is partial; proxima's `Status::Partial` carries nothing, so an early route decision on `path` has to use `parse_head_streaming` or httparse directly. The `Status::Partial` variant has no fields in the match at `proxima-protocols/src/http1_codec/h1.rs:242`.

### Bound the head

httparse's bound on header count is the length of the slot slice you hand it, and a head with more headers than slots fails with `Error::TooManyHeaders`, documented as "Parsed more headers than provided buffer can contain" (`TooManyHeaders`, `httparse-1.10.1/src/lib.rs:113-114`). The slice length is the count limit. `grep -n -i -E 'limit|max_|budget'` over `httparse-1.10.1/src/lib.rs` (run 2026-12-03) returns only matches inside the word "delimiter" (and the `allow_multiple_spaces_*` settings that mention it) and one comment about a partial request, so no byte budget on the method, path or a header line turned up.

proxima adds byte and count budgets as data, `ParserLimits`, checked after a complete parse:

```rust
#[derive(Debug, Clone, Copy)]
pub struct ParserLimits {
    pub max_method_bytes: usize,
    pub max_path_bytes: usize,
    pub max_header_line_bytes: usize,
    pub max_headers: usize,
}

impl Default for ParserLimits {
    fn default() -> Self {
        Self {
            max_method_bytes: 16,
            max_path_bytes: 8192,
            max_header_line_bytes: 8192,
            max_headers: 100,
        }
    }
}
```

Source: `ParserLimits` (`proxima-protocols/src/http1_codec/h1.rs:203-220`). A limit is passed to `parse_head_with_limits`, and breaking it is a typed error:

```rust
#[test]
fn header_count_above_limit_rejected() {
    let outcome = parse_head_with_limits(
        b"GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\nC: 3\r\n\r\n",
        ParserLimits {
            max_headers: 2,
            ..ParserLimits::default()
        },
    );
    assert_eq!(outcome, Err(ParseError::TooManyHeaders));
}
```

Source: `header_count_above_limit_rejected` (`proxima-protocols/src/http1_codec/h1.rs:446-456`). Run: `cargo test -p proxima-protocols --features http1_codec-alloc --lib header_count_above_limit_rejected`; the sibling `method_longer_than_budget_is_rejected` (`proxima-protocols/src/http1_codec/h1.rs:434-444`) does the same for the method.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h1_job_bound-the-head/proxima` (`proxima-protocols/benches/bench_http1_codec_trait.rs:193-195`, closure `proxima_bound` `:110`) / `h1_job_bound-the-head/httparse` (`proxima-protocols/benches/bench_http1_codec_trait.rs:196-198`, closure `httparse_bound` `:115`; crate `httparse`) | parse one 3-header head with a budget of 2 headers down to the typed too-many-headers error: `parse_head_with_limits` with `ParserLimits` against `Request::parse` into a 2-slot slice (`proxima-protocols/benches/bench_http1_codec_trait.rs:103-104`) | 107.65 ns | 53.256 ns | 2.02 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Proxima is about twice as slow as httparse on this row (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). Both ranges are inside ±15% (proxima 107.07-108.25 ns, httparse 52.937-53.637 ns) and do not overlap. Both arms assert their own typed error before timing (`proxima-protocols/benches/bench_http1_codec_trait.rs:189-190`). This bench does not say where proxima's extra time goes; no profile was taken.

What proxima adds or lacks for this job:

- Adds: four budgets, method bytes, path bytes, header-line bytes and header count, with defaults 16, 8192, 8192 and 100 (`proxima-protocols/src/http1_codec/h1.rs:211-219`).
- Lacks: any budget on the number of header slots above 100. The stack scratch is a fixed `MAX_HEADERS` (`proxima-protocols/src/http1_codec/h1.rs:32`), and `limits.max_headers.min(MAX_HEADERS)` caps what a caller can ask for (`proxima-protocols/src/http1_codec/h1.rs:239`).

### Parse inside a connection

httparse stops at the end of the head. A server also has to read the body, write the response and decide whether to keep the connection, which proxima keeps in separate sans-IO modules (`proxima-protocols/src/http1_codec/h1.rs:18-22`). The connection state machine is the one that calls the streaming form of the parser, with a callback per header and no allocation inside the parser:

```rust
let parsed = parse_head_streaming(
    head_buf,
    self.parser_limits,
    |header: Header<'_>| {
        header_sink.push(HeaderOffsets {
            name: offsets_into(buffer_base, header.name()),
            value: offsets_into(buffer_base, header.value()),
        });
    },
)?;
```

Source: `parse_head_streaming` (`proxima-protocols/src/http1_codec/h1_connection.rs:432-441`), library source, not a test. The state machine itself, driven over a byte slice instead of a socket, is the module's doctest:

```rust
use proxima_protocols::http1_codec::h1_body::BodyFraming;
use proxima_protocols::http1_codec::h1_connection::{Connection, Poll};

let mut conn = Connection::new();
let mut out = Vec::with_capacity(8 * 1024);

// one kernel -> userspace copy; a real listener feeds each read here
conn.feed_bytes(b"POST /submit HTTP/1.1\r\nHost: example.com\r\nContent-Length: 5\r\n\r\nhello");

loop {
    match conn.poll()? {
        Poll::NeedInput => break,
        Poll::RequestReady => {
            // `head` borrows the connection — read what the dispatch
            // needs and let the borrow end before responding, since
            // `begin_response` takes `&mut self`.
            {
                let head = conn.head().expect("head present");
                assert_eq!(head.method, b"POST");
            }
            assert_eq!(conn.body(), b"hello");

            let headers = [("content-length".to_string(), "2".to_string())];
            out.clear();
            let writer =
                conn.begin_response(200, "OK", &headers, BodyFraming::ContentLength(2), &mut out);
            // a real listener writes `out` to the socket between each step
            writer.write_chunk(b"ok", &mut out);
            writer.end_response(&mut out);
            assert!(out.starts_with(b"HTTP/1.1 200 OK\r\n"));
            assert!(out.ends_with(b"ok"));

            if conn.keep_alive() {
                conn.reset_for_next_request();
            }
            break;
        }
        other => panic!("unexpected poll outcome {other:?}"),
    }
}
# Ok::<(), proxima_protocols::http1_codec::h1_connection::ReadError>(())
```

Source: `Connection` (`proxima-protocols/src/http1_codec/h1_connection.rs:14-54`). Run: `cargo test -p proxima-protocols --features http1_codec-alloc --doc` (the module is gated on `http1_codec-alloc`, `proxima-protocols/src/http1_codec/mod.rs:61-62`). It is a doctest, so it runs with every other doctest that feature set enables.

Microbench: the `h1_dispatch` benches time proxima's connection wrapper (parse, body, response write) with no incumbent arm, and httparse stops at the end of the head; this row gives the incumbent a hand-built loop around it.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h1_job_parse-inside-a-connection/proxima` (`proxima-protocols/benches/bench_http1_codec_trait.rs:215-220`, closure `proxima_serve` `:120`; `Connection`) / `h1_job_parse-inside-a-connection/httparse_plus_hand_framing` (`proxima-protocols/benches/bench_http1_codec_trait.rs:221-226`, closure `HandFraming::serve` `:161`; `httparse::Request::parse` plus hand-written framing and response writer) | one 3-header GET head in and one `200` with a 2-byte body out, body framing and keep-alive reset included, no socket; both outputs are asserted equal to the expected bytes (`proxima-protocols/benches/bench_http1_codec_trait.rs:207-212`) | 169.78 ns | 131.69 ns | 1.29 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Proxima is about 29% slower than the hand-built httparse loop on this row (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). Both ranges are inside ±15% (proxima 169.10-170.54 ns, incumbent 131.04-132.39 ns) and do not overlap. The incumbent loop is the bench's own code, not a library (`proxima-protocols/benches/bench_http1_codec_trait.rs:136-185`), so this row compares `Connection` with that loop, not with a shipped httparse server. No profile was taken.

What proxima adds or lacks for this job:

- Adds: body framing, a response writer and keep-alive handling in the same crate, as the doctest shows with `begin_response`, `write_chunk` and `reset_for_next_request`.
- Adds: pipelined requests reuse one buffer through a cursor, per the module's own description (`proxima-protocols/src/http1_codec/h1_connection.rs:3-8`).
- Lacks: any claim here about speed. The doctest proves behaviour; no arm times a connection against httparse.

### Head to head on the same bytes

The one compiled place where both parsers run on identical input is the codec bench. It builds a request head with a chosen number of headers, then runs proxima's concrete function, proxima's codec-trait path, and httparse directly:

```rust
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
```

Source: `bench_with_input` (`proxima-protocols/benches/bench_http1_codec_trait.rs:55-89`), whose arms are `concrete` at `:56`, `trait` at `:68` and `httparse` at `:79`; the three arms are named at `proxima-protocols/benches/bench_http1_codec_trait.rs:15-22`, with 6, 30 and 80 headers (`proxima-protocols/benches/bench_http1_codec_trait.rs:51`). Run: `cargo bench -p proxima-protocols --bench bench_http1_codec_trait --features http1_codec-codec-trait` (`proxima-protocols/Cargo.toml:508-510`). The numbers are in the table under this job and in Measured.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h1_codec_trait_decode/trait/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 6 headers, through the FrameCodec trait; no socket | 191.48 ns | 182.85 ns | 1.05 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/trait/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 30 headers, through the FrameCodec trait; no socket | 566.23 ns | 522.22 ns | 1.08 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/trait/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | parse one request head, 80 headers, through the FrameCodec trait; no socket | 1.3313 µs | 1.2366 µs | 1.08 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

The `trait` arm runs the same parse through `H1RequestCodec::parse_frame`, so it also builds the frame result the trait returns. Same bytes as the `concrete` rows above; no socket is opened.

What proxima adds or lacks for this job:

- Adds: the `httparse` arm is the incumbent's home turf by the bench's own wording, "parse a request head into a borrowed slice of headers" with no body decoder (`proxima-protocols/benches/bench_http1_codec_trait.rs:19-22`).
- Lacks: a response-head arm; this page's gaps table already lists it.

## Answer table

Incumbent version: httparse 1.10.1 (`./Cargo.lock:2297-2298`; registry copy
`<cargo registry src>/*/httparse-1.10.1/`).

| question | proxima | httparse 1.10.1 |
|---|---|---|
| can I pick one over the other | no. choosing proxima's h1 codec also compiles httparse: `http1_codec` includes `dep:httparse`, `proxima-protocols/Cargo.toml:225` | httparse is the parser inside the codec, `h1.rs:1-5` |
| which is faster | the bare head parse is measured in Measured: `concrete` and `trait` against `httparse` at 6, 30 and 80 headers, one run, 2026-12-03, `930bb0fcb18`; the connection wrapper has no httparse arm, so its cost over httparse is unknown | measured on the same bytes, home turf per the bench |
| what is it | sans-IO h1 codec: head parse, body framing, response writer, connection FSM, `proxima-protocols/src/http1_codec/h1.rs:1-23` | "A push library for parsing HTTP/1.x requests and responses", `src/lib.rs:11` |
| does proxima have its own head parser | no. `parse_head_with_limits` calls `httparse::Request::parse`, `h1.rs:241-243`; the streaming variant does the same, `h1.rs:283-288` | n/a |
| response head | wraps `httparse::Response::parse`, `proxima-protocols/src/http1_codec/h1_client.rs:121-124` | `Response::parse`, `httparse-1.10.1/src/lib.rs:630` |
| `no_std` | `proxima-protocols` is `no_std` unless `std`, `proxima-protocols/src/lib.rs:27`; `http1_codec` feature pulls `dep:httparse`, `proxima-protocols/Cargo.toml:225` | `no_std` unless feature `std` (default on), `httparse-1.10.1/src/lib.rs:1`; `[features]` `default = ["std"]`, `httparse-1.10.1/Cargo.toml:40-42` |
| SIMD | inherited, none of proxima's own | SSE4.2 / AVX2 / NEON / SWAR modules, `src/simd/{sse42,avx2,neon,swar}.rs`; vectored matchers called at `httparse-1.10.1/src/lib.rs:913,1141,1201` |
| limits | `ParserLimits`: method 16 B, path 8192 B, header line 8192 B, 100 headers, `h1.rs:204-220`; checked after parse in `check_limits`, `h1.rs:326-353` | header count is the length of the caller's slice; no byte caps; proxima's own differential example records the three divergences, `examples/differential/main.rs:163,171,179` |
| header storage | stack `[EMPTY_HEADER; 100]` in the streaming path, headers surfaced via callback, `h1.rs:283-300` | caller-supplied `&mut [Header]`, `httparse-1.10.1/src/lib.rs:466,472` |
| error type | own `ParseError` (9 variants) mapped from `httparse::Error`, enum `h1.rs:161-171`, mapping `h1.rs:191-201` | `httparse::Error` |
| dependency edges | `proxima-protocols` (optional, `proxima-protocols/Cargo.toml:29`), `proxima-http` (`proxima-http/Cargo.toml:30`), root crate (`./Cargo.toml:340`) | n/a |

## Where httparse is called

| crate | declares httparse | calls it |
|---|---|---|
| `proxima-protocols` | `proxima-protocols/Cargo.toml:29` (optional, via feature `http1_codec`, `:225`) | yes: `h1.rs:241-243`, `h1.rs:283-288`, `h1_client.rs:121-124` |
| `proxima-http` | `proxima-http/Cargo.toml:30` (required, feature `std`) | no call site. `grep httparse` over `proxima-http/` returns only the Cargo.toml line. Re-exports the protocols module instead, `proxima-http/src/http1/mod.rs:22` |
| root crate (`proxima`) | `./Cargo.toml:340` (required; comment at `:336-339` says "we do NOT reimplement what it does"); workspace entry `./Cargo.toml:182` is `default-features = false` | no call in `src/`. Its only direct call is the `differential` example, `examples/differential/main.rs:187-192`, registered at `./Cargo.toml:1773-1775` |

`grep -rln 'httparse::' --include='*.rs'` over the repo (excluding `target/`,
`.wt/`, `.claude/`) finds four files: `h1.rs`, `h1_client.rs`, the `differential`
example, and `proxima-protocols/benches/bench_http1_codec_trait.rs` (`:83-85`).

Consequence: `proxima-http` has no call site, so its dependency line is not
needed for its own code. Its only visible effect is `features = ["std"]`
(`proxima-http/Cargo.toml:30`) on top of the workspace's
`default-features = false` (`./Cargo.toml:182`); httparse's `std` feature is the
one in `httparse-1.10.1/src/lib.rs:1`. The root line serves the `differential` example. Whether
dropping either builds was not tried (no builds in this pass).

## Measured

No number on this page comes from an old run. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`; each row carries its date and run count. Lower is better
in every row (time per parse). Each bench-arm cite is `file:line` of the arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h1_codec_trait_decode/concrete/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 198.05 ns | 182.85 ns | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/concrete/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 570.23 ns | 522.22 ns | 1.09 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/concrete/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `h1_codec_trait_decode/httparse/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 1.3398 µs | 1.2366 µs | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/trait/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/6` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 191.48 ns | 182.85 ns | 1.05 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/trait/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/30` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 566.23 ns | 522.22 ns | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_codec_trait_decode/trait/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:68`) / `h1_codec_trait_decode/httparse/80` (`proxima-protocols/benches/bench_http1_codec_trait.rs:79`; crate `httparse`) | 1.3313 µs | 1.2366 µs | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_parse_head/small_get_5_headers` (`benches/http/h1_dispatch.rs:50,53`) / no httparse arm | 164.17 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_connection_round_trip_no_body/get_then_200_ok` (`h1_dispatch.rs:69,73`) / no incumbent arm | 264.80 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `h1_connection_round_trip_post_with_body/post_with_5_byte_body_then_200_echo` (`h1_dispatch.rs:106,111`) / no incumbent arm | 258.75 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

The `h1_dispatch` rows time proxima's wrapper plus httparse together. They
cannot be split into "httparse cost" and "proxima cost"; only the `httparse`
arm of `bench_http1_codec_trait` can. The command that fills every row is under
Run it.


## Run it

```
cd <repo root>
cargo bench -p proxima-protocols --bench bench_http1_codec_trait --features http1_codec-codec-trait
cargo bench --bench h1_dispatch
```

- `bench_http1_codec_trait` needs `http1_codec-codec-trait`
  (`proxima-protocols/Cargo.toml:508-510`). Criterion output lands in
  `target/criterion/`.
- `h1_dispatch` (`./Cargo.toml:1310-1313`) lists no `required-features`. It
  times `parse_head`, then a full `Connection` round trip with and without a
  body (`benches/http/h1_dispatch.rs:11-19`).
- Equivalent in one place: `docs/bench_baselines.md:243,246-252` loops the same
  `--bench` names.

Run at `930bb0fcb18` on the machine named in Measured. `-p proxima-protocols` selects the crate that owns the
bench; the root crate has no `bench_http1_codec_trait` target.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| response-head overhead | an arm in the same bench calling `httparse::Response::parse` against `h1_client.rs:111-149`. No such arm exists |
| httparse SIMD effect inside proxima | a run with `-C target_cpu=native` versus default, per httparse's own guidance (`src/lib.rs:18-26`). Not in any bench script |

## Where the designs differ

| aspect | proxima | httparse |
|---|---|---|
| scope | parse is one layer. Body decode (`h1_body`), response writer (`h1_response`), connection FSM (`h1_connection`) are proxima's own, `h1.rs:16-22` | head parse only |
| resource limits | byte caps and header-count cap enforced after a complete parse, `h1.rs:326-353` | none |
| partial input | maps `httparse::Status::Partial` to `Status::Partial` / `StreamingStatus::Partial`, `h1.rs:242,287` | returns `Status::Partial` |
| lifetimes | re-slices httparse's `&str` fields back to the input buffer's lifetime so results outlive the `Request`, `h1.rs:314-324` | borrows from the buffer and the header slice |
| allocation | `RequestHead.headers` is a `SmallVec` with inline cap `sized::HEADER_INLINE_CAP`; heap only past that, `h1.rs:101`. Streaming path allocates nothing | none |
| response head allocation | collects headers into a `Vec<Header>` per response, `h1_client.rs:135-139`, unlike the request streaming path | none |
| header scratch | 100 slots on the stack per call, `h1.rs:32,283` | caller's choice |
