//! proxima-vs-memcache, job "Several servers, sharding, and a pool": N
//! concurrent GETs through ONE client handle against one canned loopback
//! memcached text-protocol server, wall clock per batch. proxima's `Client`
//! keeps one cached connection ("pool of one",
//! proxima-memcached/src/client/pipe.rs:56-58). The `memcache` crate's
//! `Client::with_pool_size` keeps an r2d2 pool of N connections and is driven
//! by N persistent worker threads, since the crate is blocking
//! (design-favors: incumbent). Parity is asserted before timing: both arms
//! read the value `hello` for every call. The `memcache` crate defaults to the
//! binary protocol, so its url carries `?protocol=ascii` to speak the same
//! text protocol proxima and the canned server speak.
//!
//! ids: `memcache_jobs/pool/<proxima|memcache>/<n>`.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::future::join_all;
use proxima::prelude::*;
use vsx_arms::{KEY, VALUE, spawn_memcached_server};

const BATCH_SIZES: [usize; 3] = [1, 8, 64];

async fn proxima_batch(client: &Client, batch: usize) -> usize {
    let calls = (0..batch).map(|_| async {
        let text = client
            .call("GET", "")
            .body(KEY)
            .send()
            .await
            .expect("proxima memcached send")
            .text()
            .await
            .expect("proxima memcached body");
        assert!(text.contains(VALUE), "got: {text:?}");
    });
    join_all(calls).await.len()
}

/// N persistent workers sharing one pooled `memcache::Client`; a batch wakes
/// all N and waits for N completions, so thread spawn is not in the timing.
struct ThreadedPool {
    starts: Vec<Sender<()>>,
    done: Receiver<()>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadedPool {
    fn new(client: &memcache::Client, size: usize) -> Self {
        let (done_tx, done) = channel();
        let (starts, workers) = (0..size)
            .map(|_| {
                let (start_tx, start_rx) = channel::<()>();
                let client = client.clone();
                let done_tx = done_tx.clone();
                let worker = thread::spawn(move || {
                    while start_rx.recv().is_ok() {
                        let value: Option<String> = client.get(KEY).expect("memcache get");
                        assert_eq!(value.as_deref(), Some(VALUE));
                        done_tx.send(()).expect("batch collector alive");
                    }
                });
                (start_tx, worker)
            })
            .unzip();
        Self { starts, done, workers }
    }

    fn batch(&self) -> usize {
        self.starts.iter().for_each(|start| start.send(()).expect("worker alive"));
        self.starts.iter().map(|_| self.done.recv().expect("worker done")).count()
    }
}

impl Drop for ThreadedPool {
    fn drop(&mut self) {
        self.starts.clear();
        self.workers.drain(..).for_each(|worker| {
            let _ = worker.join();
        });
    }
}

fn pool(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let addr = runtime.block_on(spawn_memcached_server());

    let client = Client::builder()
        .memcached(format!("memcached://{addr}"))
        .build()
        .expect("build proxima client");
    assert_eq!(futures::executor::block_on(proxima_batch(&client, 8)), 8);

    let mut group = criterion.benchmark_group("memcache_jobs/pool");
    for batch in BATCH_SIZES {
        group.bench_with_input(BenchmarkId::new("proxima", batch), &batch, |bencher, &batch| {
            bencher.iter(|| futures::executor::block_on(proxima_batch(&client, batch)));
        });
        let incumbent = memcache::Client::with_pool_size(format!("memcache://{addr}?protocol=ascii"), batch as u32)
            .expect("memcache connect");
        let workers = ThreadedPool::new(&incumbent, batch);
        assert_eq!(workers.batch(), batch);
        group.bench_with_input(BenchmarkId::new("memcache", batch), &batch, |bencher, _| {
            bencher.iter(|| workers.batch());
        });
    }
    group.finish();
}

criterion_group!(benches, pool);
criterion_main!(benches);
