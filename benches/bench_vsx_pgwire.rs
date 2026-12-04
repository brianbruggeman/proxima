#![allow(clippy::unwrap_used, clippy::expect_used)]

//! proxima-vs-tokio-postgres, job "Connect and query": open a connection,
//! authenticate (cleartext password), run one `select 1`, read the rows.
//! Both arms dial the SAME canned loopback server (a hand-written pgwire
//! backend that answers cleartext auth, one simple Query, and Terminate),
//! so the wall clock per iteration is connect + auth + one query round trip.
//!
//! Allocation budget: this is a socket bench, the budget is not zero. Each
//! iteration builds a fresh client, so connection setup is counted on
//! purpose; neither arm reuses a cached connection. design-favors: neutral
//! (both arms run a full client stack against the same peer).
//!
//! ids: `pgwire_jobs/connect_and_query/<proxima|tokio_postgres>`.
//! Run: `cargo bench --bench bench_vsx_pgwire --features "pgwire-client tokio
//! runtime-prime-executor runtime-prime-reactor runtime-prime-bgpool
//! runtime-prime-inbox-alloc"`.

use std::net::SocketAddr;

use criterion::{Criterion, criterion_group, criterion_main};
use proxima::prelude::*;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const PASSWORD: &str = "proxima";

fn message(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 5);
    out.push(tag);
    out.extend_from_slice(&(body.len() as i32 + 4).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn query_reply() -> Vec<u8> {
    let mut row_description = Vec::new();
    row_description.extend_from_slice(&1i16.to_be_bytes());
    row_description.extend_from_slice(b"?column?\0");
    row_description.extend_from_slice(&0i32.to_be_bytes());
    row_description.extend_from_slice(&0i16.to_be_bytes());
    row_description.extend_from_slice(&23i32.to_be_bytes());
    row_description.extend_from_slice(&4i16.to_be_bytes());
    row_description.extend_from_slice(&(-1i32).to_be_bytes());
    row_description.extend_from_slice(&0i16.to_be_bytes());
    let mut data_row = Vec::new();
    data_row.extend_from_slice(&1i16.to_be_bytes());
    data_row.extend_from_slice(&1i32.to_be_bytes());
    data_row.extend_from_slice(b"1");
    let mut out = message(b'T', &row_description);
    out.extend(message(b'D', &data_row));
    out.extend(message(b'C', b"SELECT 1\0"));
    out.extend(message(b'Z', b"I"));
    out
}

fn auth_ok_and_ready() -> Vec<u8> {
    let mut out = message(b'R', &0i32.to_be_bytes());
    out.extend(message(b'S', b"server_version\x0016.0\0"));
    out.extend(message(b'S', b"client_encoding\0UTF8\0"));
    let mut key_data = Vec::new();
    key_data.extend_from_slice(&1i32.to_be_bytes());
    key_data.extend_from_slice(&2i32.to_be_bytes());
    out.extend(message(b'K', &key_data));
    out.extend(message(b'Z', b"I"));
    out
}

async fn read_startup(sock: &mut TcpStream) -> std::io::Result<()> {
    loop {
        let len = sock.read_i32().await?;
        let mut rest = vec![0u8; (len - 4) as usize];
        sock.read_exact(&mut rest).await?;
        let code = i32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
        if code == 80_877_103 {
            sock.write_all(b"N").await?;
            continue;
        }
        return Ok(());
    }
}

async fn read_tagged(sock: &mut TcpStream) -> std::io::Result<(u8, Vec<u8>)> {
    let tag = sock.read_u8().await?;
    let len = sock.read_i32().await?;
    let mut body = vec![0u8; (len - 4) as usize];
    sock.read_exact(&mut body).await?;
    Ok((tag, body))
}

async fn serve_connection(mut sock: TcpStream) -> std::io::Result<()> {
    read_startup(&mut sock).await?;
    sock.write_all(&message(b'R', &3i32.to_be_bytes())).await?;
    let (tag, body) = read_tagged(&mut sock).await?;
    assert_eq!(tag, b'p', "expected a password message");
    assert_eq!(&body[..body.len() - 1], PASSWORD.as_bytes(), "wrong password");
    sock.write_all(&auth_ok_and_ready()).await?;
    let reply = query_reply();
    loop {
        let (tag, _) = read_tagged(&mut sock).await?;
        match tag {
            b'Q' => sock.write_all(&reply).await?,
            _ => return Ok(()),
        }
    }
}

async fn canned_server() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(serve_connection(sock));
        }
    });
    addr
}

async fn tokio_postgres_query(addr: SocketAddr) -> usize {
    let config = format!(
        "host=127.0.0.1 port={} user=postgres password={PASSWORD} dbname=postgres",
        addr.port()
    );
    let (client, connection) = tokio_postgres::connect(&config, tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");
    let driver = tokio::spawn(connection);
    let messages = client.simple_query("select 1").await.expect("simple_query");
    let rows = messages
        .iter()
        .filter_map(|message| match message {
            tokio_postgres::SimpleQueryMessage::Row(row) => Some(row.get(0).map(str::to_owned)),
            _ => None,
        })
        .collect::<Vec<_>>();
    drop(client);
    let _ = driver.await;
    assert_eq!(rows, vec![Some("1".to_owned())]);
    rows.len()
}

async fn proxima_query(addr: SocketAddr) -> usize {
    let dsn = format!(
        "postgres://postgres:{PASSWORD}@127.0.0.1:{}/postgres",
        addr.port()
    );
    let client = Client::builder()
        .pgwire(dsn)
        .build()
        .expect("build client");
    let response = client
        .call("QUERY", "/")
        .body("select 1")
        .send()
        .await
        .expect("proxima pgwire send");
    let bytes = response.bytes().await.expect("proxima pgwire body");
    let reply: Value = serde_json::from_slice(&bytes).expect("decode pgwire reply");
    assert_eq!(reply["kind"], "query", "expected a query reply, got {reply}");
    let rows = reply["rows"].as_array().expect("rows array");
    assert!(
        rows[0].to_string().contains('1'),
        "row must carry the value 1, got {reply}"
    );
    rows.len()
}

fn connect_and_query(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let addr = runtime.block_on(canned_server());

    let proxima_rows = futures::executor::block_on(proxima_query(addr));
    let incumbent_rows = runtime.block_on(tokio_postgres_query(addr));
    assert_eq!(
        proxima_rows, incumbent_rows,
        "both arms must read the same one row before timing"
    );

    let mut group = criterion.benchmark_group("pgwire_jobs/connect_and_query");
    group.bench_function("proxima", |bencher| {
        bencher.iter(|| futures::executor::block_on(proxima_query(addr)));
    });
    group.bench_function("tokio_postgres", |bencher| {
        bencher.iter(|| runtime.block_on(tokio_postgres_query(addr)));
    });
    group.finish();
}

criterion_group!(benches, connect_and_query);
criterion_main!(benches);
