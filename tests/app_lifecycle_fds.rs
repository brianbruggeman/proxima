//! An `App` built with its own runtime, served, drained and dropped must give
//! every file descriptor it opened back to the process. The loop below is the
//! lifecycle `tools/rekt/benches/bench_axum_jobs.rs` repeats per iteration
//! (one request held in the handler, one keep-alive connection, graceful
//! drain, drop); a leak of even one descriptor per lifecycle exhausts a
//! 1024-descriptor process within a few hundred iterations.

#![allow(clippy::unwrap_used, clippy::expect_used)]
#![cfg(unix)]

use std::future::Future;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::future::join;
use proxima::error::ProximaError;
use proxima::pipe::into_handle;
use proxima::request::{Request, Response};
use proxima::{App, RunConfig, SendPipe};

const LIFECYCLES: usize = 50;
const REQUEST: &[u8] = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";

struct Held {
    arrived: mpsc::Sender<()>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
}

struct HeldPipe {
    held: Arc<Held>,
}

impl SendPipe for HeldPipe {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let held = self.held.clone();
        async move {
            let _ = held.arrived.send(());
            let release = held.release.lock().unwrap().take();
            if let Some(release) = release {
                let _ = release.await;
            }
            Ok(Response::ok("Hello, World!"))
        }
    }
}

fn open_fds() -> usize {
    std::fs::read_dir("/dev/fd").expect("list /dev/fd").count()
}

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind probe");
    listener.local_addr().expect("probe addr")
}

fn serve_and_drain_once() {
    let (arrived_tx, arrived) = mpsc::channel();
    let (release, release_rx) = oneshot::channel();
    let held = Arc::new(Held {
        arrived: arrived_tx,
        release: Mutex::new(Some(release_rx)),
    });
    let app = App::builder()
        .with_defaults()
        .and_then(|builder| builder.with_runtime_cores(1).build())
        .expect("build app");
    app.mount("/", into_handle(HeldPipe { held }))
        .expect("mount pipe");
    let addr = free_addr();
    let server = block_on(app.serve(RunConfig::http(addr))).expect("serve");
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.write_all(REQUEST).expect("write request");
    arrived
        .recv_timeout(Duration::from_secs(5))
        .expect("request reached the handler");
    block_on(join(server.drain(), async move {
        let _ = release.send(());
    }));
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    let mut reply = [0u8; 4096];
    let read = stream.read(&mut reply).expect("read reply");
    assert!(reply[..read].starts_with(b"HTTP/1.1 200"));
}

#[test]
fn serving_and_draining_an_app_returns_every_descriptor() {
    serve_and_drain_once();
    let before = open_fds();
    let mut per_lifecycle = Vec::with_capacity(LIFECYCLES);
    for _ in 0..LIFECYCLES {
        serve_and_drain_once();
        per_lifecycle.push(open_fds());
    }
    let after = open_fds();
    assert!(
        after <= before,
        "descriptors before {before}, after {LIFECYCLES} lifecycles {after}; per lifecycle {per_lifecycle:?}"
    );
}
