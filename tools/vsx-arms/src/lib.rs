//! loopback peers shared by the vsx-arms benches. Each is a hand-written
//! tokio server answering one fixed reply, so both arms of a bench talk to the
//! SAME peer and the wall clock is client work plus one socket round trip.

use std::net::SocketAddr;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub const KEY: &str = "bench:key";
pub const VALUE: &str = "hello";

const RESP_BULK: &[u8] = b"$5\r\nhello\r\n";
const RESP_HELLO_MAP: &[u8] = b"%1\r\n$6\r\nserver\r\n$5\r\nredis\r\n";
const RESP_OK: &[u8] = b"+OK\r\n";

/// one RESP command from the front of `buffer`: its arguments and how many
/// bytes it consumed, or `None` while the command is still incomplete.
fn parse_resp_command(buffer: &[u8]) -> Option<(Vec<&[u8]>, usize)> {
    let line_end = |from: usize| buffer[from..].windows(2).position(|pair| pair == b"\r\n").map(|at| from + at);
    if buffer.first() != Some(&b'*') {
        return None;
    }
    let header_end = line_end(0)?;
    let count: usize = std::str::from_utf8(&buffer[1..header_end]).ok()?.parse().ok()?;
    let mut cursor = header_end + 2;
    let mut args = Vec::with_capacity(count);
    for _ in 0..count {
        let len_end = line_end(cursor)?;
        let len: usize = std::str::from_utf8(&buffer[cursor + 1..len_end]).ok()?.parse().ok()?;
        let start = len_end + 2;
        let end = start + len;
        if buffer.len() < end + 2 {
            return None;
        }
        args.push(&buffer[start..end]);
        cursor = end + 2;
    }
    Some((args, cursor))
}

async fn serve_resp(mut sock: TcpStream) {
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    loop {
        let Ok(read) = sock.read(&mut chunk).await else { return };
        if read == 0 {
            return;
        }
        buffer.extend_from_slice(&chunk[..read]);
        let mut reply = Vec::new();
        let mut consumed = 0;
        while let Some((args, used)) = parse_resp_command(&buffer[consumed..]) {
            let verb = args.first().map(|verb| verb.to_ascii_uppercase()).unwrap_or_default();
            match verb.as_slice() {
                b"GET" => reply.extend_from_slice(RESP_BULK),
                b"HELLO" => reply.extend_from_slice(RESP_HELLO_MAP),
                _ => reply.extend_from_slice(RESP_OK),
            }
            consumed += used;
        }
        buffer.drain(..consumed);
        if !reply.is_empty() && sock.write_all(&reply).await.is_err() {
            return;
        }
    }
}

async fn serve_memcached(mut sock: TcpStream) {
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    loop {
        let Ok(read) = sock.read(&mut chunk).await else { return };
        if read == 0 {
            return;
        }
        buffer.extend_from_slice(&chunk[..read]);
        let mut reply = Vec::new();
        while let Some(end) = buffer.windows(2).position(|pair| pair == b"\r\n") {
            let line = String::from_utf8_lossy(&buffer[..end]).into_owned();
            buffer.drain(..end + 2);
            let mut words = line.split_whitespace();
            match words.next() {
                Some("get" | "gets") => {
                    for key in words {
                        reply.extend_from_slice(format!("VALUE {key} 0 {}\r\n{VALUE}\r\n", VALUE.len()).as_bytes());
                    }
                    reply.extend_from_slice(b"END\r\n");
                }
                Some("version") => reply.extend_from_slice(b"VERSION 1.6.0\r\n"),
                _ => reply.extend_from_slice(b"ERROR\r\n"),
            }
        }
        if !reply.is_empty() && sock.write_all(&reply).await.is_err() {
            return;
        }
    }
}

async fn accept_loop<F, Fut>(listener: TcpListener, serve: F)
where
    F: Fn(TcpStream) -> Fut + Send + Copy + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    loop {
        let Ok((sock, _)) = listener.accept().await else { return };
        let _ = sock.set_nodelay(true);
        tokio::spawn(serve(sock));
    }
}

async fn spawn_tcp<F, Fut>(serve: F) -> SocketAddr
where
    F: Fn(TcpStream) -> Fut + Send + Copy + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(accept_loop(listener, serve));
    addr
}

/// a RESP peer: `GET` answers the bulk string `hello`, `HELLO` answers a RESP3
/// map, every other command answers `+OK`. Pipelined commands are answered in order.
pub async fn spawn_resp_server() -> SocketAddr {
    spawn_tcp(serve_resp).await
}

/// a memcached text-protocol peer: `get <key>...` answers `hello` per key.
pub async fn spawn_memcached_server() -> SocketAddr {
    spawn_tcp(serve_memcached).await
}
