// the proxima-vs-wrk-oha page's job "Describe a staged run in a file": time from the plan reaching the tool to the
// first request arriving at a loopback server.
//   rekt:            the `rek` binary (tools/rekt/src/main.rs:26-38) handed a TOML plan, spawned as a process.
//   rekt_in_process: not an incumbent comparison: `LoadPlan::from_toml` then `engine::run` on a thread, which is
//                    the same code path without exec and dynamic linking, so the process-level arms can be split
//                    into tool cost and spawn cost.
//   wrk:             `wrk -t1 -c1 -s <script.lua>` spawned as a process. wrk has no stages, so the Lua script carries
//                    the method and path and the duration is the -d flag.
//   oha:             `oha -c 1 -z <duration> --no-tui <url>`, flags only. oha is not installed on every box; when it
//                    is absent the arm prints one skip line and measures nothing.
// the server is a std TcpListener on 127.0.0.1:0 per iteration. the clock starts immediately before the spawn (or the
// parse, for rekt_in_process) and stops at the first read that returns request bytes on the server side. the tool is
// killed once that instant is taken, so stage length is not in the timing. plan-file and script writes are excluded.
// all arms run one core/thread and one connection. rekt and oha are paced at 1000/s; wrk has no pacing flag.
// the rekt stage is paced because a flat-out stage (no `rate`) on cores = 1 sent no request until the stage ended
// (measured against nc: a 2s stage delivered its first line at +2.0s, a 30s stage none within 6s), which is a rekt
// finding recorded in the commit report, not something this bench can time.
//   oha: `-q 1000` is oha's per-second pacing flag, and `-z`, `-c` and `--no-tui` are oha flags as documented.
// before timing, each present arm must deliver the same request line, `GET / HTTP/1.1`, or the bench exits non-zero.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use rekt::engine;
use rekt::scenario::LoadPlan;

const REQUEST_LINE: &str = "GET / HTTP/1.1";
const REPLY: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok";
const FIRST_REQUEST_WAIT: Duration = Duration::from_secs(10);
const IN_PROCESS_STAGE: &str = "200ms";
const PROCESS_STAGE: &str = "30s";
const LUA: &str = "wrk.method = \"GET\"\nwrk.path = \"/\"\nrequest = function()\n  return wrk.format(\"GET\", \"/\")\nend\n";

fn fail(message: &str) -> ! {
    eprintln!("bench_wrk_oha_jobs: {message}");
    std::process::exit(1)
}

fn or_fail<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => fail(&error.to_string()),
    }
}

struct FirstRequest {
    at: Instant,
    line: String,
}

struct Sink {
    addr: SocketAddr,
    first: Receiver<FirstRequest>,
    stop: Arc<AtomicBool>,
    accept: JoinHandle<()>,
}

fn serve_connection(mut stream: TcpStream, stop: &AtomicBool, first: &AtomicBool, sender: &Sender<FirstRequest>) {
    or_fail(stream.set_read_timeout(Some(Duration::from_millis(50))));
    let mut seen = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut arrived = None;
    while !stop.load(Ordering::Relaxed) {
        let read = match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => read,
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(_) => return,
        };
        let at = *arrived.get_or_insert_with(Instant::now);
        seen.extend_from_slice(&chunk[..read]);
        while let Some(end) = seen
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
        {
            let head = String::from_utf8_lossy(&seen[..end]).into_owned();
            seen.drain(..end + 4);
            if !first.swap(true, Ordering::SeqCst) {
                let line = head.lines().next().unwrap_or("").to_string();
                let _ = sender.send(FirstRequest { at, line });
            }
            if stream.write_all(REPLY).is_err() {
                return;
            }
            arrived = None;
        }
    }
}

fn start_sink() -> Sink {
    let listener = or_fail(TcpListener::bind("127.0.0.1:0"));
    let addr = or_fail(listener.local_addr());
    let (sender, first) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let seen_first = Arc::new(AtomicBool::new(false));
    let accept_stop = stop.clone();
    let accept = thread::spawn(move || {
        let mut handlers = Vec::new();
        for stream in listener.incoming() {
            if accept_stop.load(Ordering::Relaxed) {
                break;
            }
            let Ok(stream) = stream else { continue };
            or_fail(stream.set_nodelay(true));
            let (stop, seen_first, sender) = (accept_stop.clone(), seen_first.clone(), sender.clone());
            handlers.push(thread::spawn(move || serve_connection(stream, &stop, &seen_first, &sender)));
        }
        handlers.into_iter().for_each(|handler| {
            let _ = handler.join();
        });
    });
    Sink { addr, first, stop, accept }
}

impl Sink {
    fn url(&self) -> String {
        format!("http://{}/", self.addr)
    }

    fn first_request(&self) -> FirstRequest {
        or_fail(
            self.first
                .recv_timeout(FIRST_REQUEST_WAIT)
                .map_err(|error| format!("no request reached the server: {error}")),
        )
    }

    fn close(self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        let _ = self.accept.join();
    }
}

fn plan_text(url: &str, stage: &str) -> String {
    format!(
        "cores = 1\nconnections_per_core = 1\n\n[[scenario]]\nname = \"staged\"\nurl = \"{url}\"\n\n[scenario.request]\nmethod = \"GET\"\npath = \"/\"\n\n[[scenario.stage]]\nrate = \"1000/s\"\nduration = \"{stage}\"\n"
    )
}

fn tool_present(name: &str) -> bool {
    match Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Err(error) => error.kind() != ErrorKind::NotFound,
        Ok(_) => true,
    }
}

struct Arrival {
    elapsed: Duration,
    line: String,
}

fn reap(mut child: Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_quiet(command: &mut Command) -> Child {
    or_fail(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn(),
    )
}

fn arrival(started: Instant, first: FirstRequest) -> Arrival {
    Arrival {
        elapsed: first.at.saturating_duration_since(started),
        line: first.line,
    }
}

fn rekt_once(bin: &Path, dir: &Path) -> Arrival {
    let sink = start_sink();
    let plan = dir.join("staged.toml");
    or_fail(std::fs::write(&plan, plan_text(&sink.url(), PROCESS_STAGE)));
    let started = Instant::now();
    let child = spawn_quiet(Command::new(bin).arg(&plan));
    let found = arrival(started, sink.first_request());
    reap(child);
    sink.close();
    found
}

fn rekt_in_process_once() -> Arrival {
    let sink = start_sink();
    let text = plan_text(&sink.url(), IN_PROCESS_STAGE);
    let started = Instant::now();
    let running = thread::spawn(move || {
        let plan = or_fail(LoadPlan::from_toml(&text));
        or_fail(engine::run(&plan));
    });
    let found = arrival(started, sink.first_request());
    let _ = running.join();
    sink.close();
    found
}

fn wrk_once(script: &Path) -> Arrival {
    let sink = start_sink();
    let started = Instant::now();
    let child = spawn_quiet(
        Command::new("wrk")
            .args(["-t1", "-c1", "-d30s", "-s"])
            .arg(script)
            .arg(sink.url()),
    );
    let found = arrival(started, sink.first_request());
    reap(child);
    sink.close();
    found
}

fn oha_once() -> Arrival {
    let sink = start_sink();
    let started = Instant::now();
    let child = spawn_quiet(
        Command::new("oha")
            .args(["-c", "1", "-z", "30s", "-q", "1000", "--no-tui"])
            .arg(sink.url()),
    );
    let found = arrival(started, sink.first_request());
    reap(child);
    sink.close();
    found
}

fn assert_parity(arm: &str, found: &Arrival) {
    if found.line != REQUEST_LINE {
        fail(&format!("{arm}: first request line {:?} != {REQUEST_LINE:?}", found.line));
    }
}

fn rekt_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rek"))
}

fn time_arm(group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>, arm: &str, mut once: impl FnMut() -> Arrival) {
    eprintln!("wrk_oha_jobs/staged_run/{arm}: parity probe");
    assert_parity(arm, &once());
    group.bench_function(arm, |b| b.iter_custom(|iters| (0..iters).map(|_| once().elapsed).sum()));
}

fn bench_staged_run(c: &mut Criterion) {
    let dir = or_fail(tempfile::tempdir());
    let script = dir.path().join("staged.lua");
    or_fail(std::fs::write(&script, LUA));
    let mut group = c.benchmark_group("wrk_oha_jobs/staged_run");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    time_arm(&mut group, "rekt", || rekt_once(&rekt_bin(), dir.path()));
    time_arm(&mut group, "rekt_in_process", rekt_in_process_once);
    if tool_present("wrk") {
        time_arm(&mut group, "wrk", || wrk_once(&script));
    } else {
        eprintln!("wrk_oha_jobs/staged_run/wrk: skipped, `wrk` is not on PATH");
    }
    if tool_present("oha") {
        time_arm(&mut group, "oha", oha_once);
    } else {
        eprintln!("wrk_oha_jobs/staged_run/oha: skipped, `oha` is not on PATH");
    }
    group.finish();
}

criterion_group!(benches, bench_staged_run);
criterion_main!(benches);
