//! proxima-vs-redis-rs, job "Share a pool of connections": N concurrent GETs
//! through ONE client handle against one canned loopback RESP server, wall
//! clock per batch. proxima's `Client` keeps one cached connection ("pool of
//! one", proxima-redis/src/client/pipe.rs:30-34); redis-rs shares one
//! `MultiplexedConnection` across tasks, which is its design point
//! (design-favors: incumbent). Parity is asserted before timing: both arms
//! read the bulk string `hello` for every call.
//!
//! ids: `redis_jobs/pool/<proxima|redis_rs>/<n>`.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::future::join_all;
use proxima::prelude::*;
use vsx_arms::{KEY, VALUE, spawn_resp_server};

const BATCH_SIZES: [usize; 3] = [1, 8, 64];

async fn proxima_batch(client: &Client, batch: usize) -> usize {
    let calls = (0..batch).map(|_| async {
        let bytes = client
            .call("GET", "/")
            .body(KEY)
            .send()
            .await
            .expect("proxima redis send")
            .bytes()
            .await
            .expect("proxima redis body");
        assert_eq!(&bytes[..], format!("${}\r\n{VALUE}\r\n", VALUE.len()).as_bytes());
    });
    join_all(calls).await.len()
}

async fn redis_batch(connection: &redis::aio::MultiplexedConnection, batch: usize) -> usize {
    let calls = (0..batch).map(|_| {
        let mut connection = connection.clone();
        async move {
            let value: String = redis::cmd("GET")
                .arg(KEY)
                .query_async(&mut connection)
                .await
                .expect("redis-rs get");
            assert_eq!(value, VALUE);
        }
    });
    join_all(calls).await.len()
}

fn pool(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let addr = runtime.block_on(spawn_resp_server());

    let client = Client::builder()
        .redis(format!("redis://{addr}"))
        .build()
        .expect("build proxima client");
    let connection = runtime.block_on(async {
        redis::Client::open(format!("redis://{addr}"))
            .expect("open redis-rs client")
            .get_multiplexed_async_connection()
            .await
            .expect("redis-rs connect")
    });

    assert_eq!(futures::executor::block_on(proxima_batch(&client, 8)), 8);
    assert_eq!(runtime.block_on(redis_batch(&connection, 8)), 8);

    let mut group = criterion.benchmark_group("redis_jobs/pool");
    for batch in BATCH_SIZES {
        group.bench_with_input(BenchmarkId::new("proxima", batch), &batch, |bencher, &batch| {
            bencher.iter(|| futures::executor::block_on(proxima_batch(&client, batch)));
        });
        group.bench_with_input(BenchmarkId::new("redis_rs", batch), &batch, |bencher, &batch| {
            bencher.iter(|| runtime.block_on(redis_batch(&connection, batch)));
        });
    }
    group.finish();
}

criterion_group!(benches, pool);
criterion_main!(benches);
