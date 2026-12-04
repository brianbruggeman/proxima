//! Allocations per rate-limit call under the default `NoopTelemetry`.
//!
//! Runs in its own binary so the process-wide counter sees only this test.
//! Each call is polled once on a no-op waker; the request is built before the
//! counted window, so the counts cover the limiter and the 429 build only.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::task::noop_waker_ref;
use proxima_core::ProximaError;
use proxima_primitives::pipe::{
    KeyExtractor, RateLimit, Request, Response, SendPipe, TokenBucketConfig,
};
use proxima_test::alloc_count::{CountingAllocator, allocations, reset};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const ADMITTED_ALLOCATIONS: usize = 8;
const REFUSED_ALLOCATIONS: usize = 11;
const INNER_ONLY_ALLOCATIONS: usize = 0;

#[derive(Clone)]
struct StaticOk;

impl SendPipe for StaticOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        async { Ok(Response::ok("ok")) }
    }
}

fn request() -> Request<Bytes> {
    Request::builder()
        .method("GET")
        .path("/")
        .build()
        .expect("request builds")
}

fn allocations_in_one_call<Pipe>(pipe: &Pipe) -> (usize, u16)
where
    Pipe: SendPipe<In = Request<Bytes>, Out = Response<Bytes>, Err = ProximaError>,
{
    let input = request();
    let mut context = Context::from_waker(noop_waker_ref());
    reset();
    let mut future = pin!(pipe.call(input));
    let polled = future.as_mut().poll(&mut context);
    let used = allocations();
    match polled {
        Poll::Ready(Ok(response)) => (used, response.status),
        other => panic!("call did not complete in one poll: {:?}", other.is_ready()),
    }
}

#[test]
fn rate_limit_allocations_per_call_under_noop_telemetry() {
    let limiter = RateLimit::new(
        StaticOk,
        TokenBucketConfig {
            capacity: 2,
            refill_per_sec: 0,
        },
        KeyExtractor::ConstantKey("global".into()),
    );

    let (inner_only, _) = allocations_in_one_call(&StaticOk);
    let (warmup, warmup_status) = allocations_in_one_call(&limiter);
    let (admitted, admitted_status) = allocations_in_one_call(&limiter);
    let (refused, refused_status) = allocations_in_one_call(&limiter);

    eprintln!(
        "rate_limit allocations per call: inner_only={inner_only} warmup={warmup} admitted={admitted} refused={refused}"
    );
    assert_eq!((warmup_status, admitted_status, refused_status), (200, 200, 429));
    assert_eq!(inner_only, INNER_ONLY_ALLOCATIONS, "inner pipe alone");
    assert_eq!(admitted, ADMITTED_ALLOCATIONS, "admitted call");
    assert_eq!(refused, REFUSED_ALLOCATIONS, "refused call");
}
