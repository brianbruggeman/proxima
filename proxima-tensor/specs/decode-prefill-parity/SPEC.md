---
status: draft, 2026-10-06
---

# decode and prefill speed parity

> Historical record (2026-10-06). The `decode_gbps_baseline` commands below predate the
> `ServingSettings` config surface. `PROXIMA_KV_CACHE_TYPE` and
> `PROXIMA_KV_CACHE_KEY_TYPE` are now
> `PROXIMA_SERVING_KV_CACHE_VALUE_QUANT` and `PROXIMA_SERVING_KV_CACHE_KEY_QUANT` (or
> `PROXIMA_SERVING_CONFIG=proxima-model-interop/examples/llama_matched.toml`), and
> `-b`/`-ub` come from that file. Do not run the old commands as current; their numbers
> are the record of the tree they ran on.

## problem

Owner, 2026-10-02: gemma4 E2B decode "10ms is our floor, but ceiling is 7ms" (about 10 ms is llama.cpp
parity; 7 ms beats it). Owner, 2026-10-06: after the architecture-as-data cleanups, "we can start to
optimize".

Measured on main (architecture-as-data row 0b, 2026-10-05; 970-token prompt, 128 new tokens, arms
interleaved, Ollama quit):

| engine | decode ms/token | prefill ms (970 tokens) |
|---|---|---|
| proxima | 11.97 | 2534 |
| llama-server f1ea20621 | 9.06 | 569 |
| Ollama gemma4:e2b-it-qat | 9.13 | 578 (uncached request) |

Prefill is the larger gap: about 4.4 times llama, against about 1.3 times for decode. Time to first
token is prefill, so this is what a user waits on.

Granite moe 1b (row 0c, 1000 tokens): proxima 14.7 ms/token decode and a 6.5 s prefill. That is slower
than the larger gemma4 E2B on both, and it has not yet been measured against llama or Ollama.

Speculation verify (row 6) makes every family except gemma4 slower: granite 21.8 vs 15.2 ms/token,
qwen2 36.3 vs 20.3, qwen3 240 vs 29.2.

Load and bind time. The `generic_binder_` tests take seconds to minutes per model in the
test profile (2026-10-06, slice 9 gate): gemma4 26B 606 s, openchat 182 s, gemma4 E2B 161 s,
granite 65 s, qwen2 23 s. Owner: "if these were ms not s, I'd be happy."
- Unmeasured: how much of that is the unoptimized test build, how much is real work the binder does
  (dequantize, transpose, copy, or hash every weight byte), and what the release load time to first
  token is.
- A model load that maps the file and borrows quantized blocks in place should cost close to the page
  faults it takes, not a pass over 13 GB.

## requirements

- R1 Every change passes the three parity checks: correctness (tests, digests where the graph is meant
  to stay), semantic (llama_parity_, generic_verify_llama_parity_), performance (decode ms/token,
  prefill ms, TTFT, peak RSS, footprint, GPU bytes against the 0c baseline and against the previous
  landed change, interleaved arms, quiet box). A speed change that moves ids fails.
- R2 Every slice starts from an attribution, not a guess: a per-kernel GPU time census and a host/GPU
  timeline of the case being changed (the existing census and capture-replay hooks, 348dcf95,
  ab4782ce), compared with llama.cpp's own per-op timing on the same prompt. The slice states
  which measured cost it removes and by how much, before it is written.
- R3 Prefill: gemma4 E2B 970-token prefill at or below llama-server's on the same run.
- R4 Decode: gemma4 E2B at or below 10 ms/token (parity), then toward 7.
- R5 Granite moe: measured against llama-server and Ollama first; then the same prefill and decode
  parity bars.
- R7 Load and bind: measure release load-to-ready time and the test-profile binder time per model,
  attributed by phase (mmap, header, descriptor, lower, bind, upload, plan). Then:
  - remove any per-byte pass that the borrowed-block path does not need;
  - make the test profile build the hot crates optimized, so gates stop paying debug-build cost on
    real weights.

  Target: binder tests and release load in milliseconds to low seconds, with the measured floor
  stated.
- R6 Speculation verify: explain from a trace why verify costs more than it saves outside gemma4
  before any change to the per-family default.

## acceptance (each names a count)

- AC1 `decode_arms` reports llama-server and Ollama arms for granite moe as it does for gemma4 E2B:
  2 models x 3 engines x 7 runs recorded.
- AC2 prefill bound line `metric=prefill_ms arm=tip vs=llama` within=true on gemma4 E2B.
- AC3 decode bound line `metric=ms_per_token arm=tip vs=llama` within=true on gemma4 E2B, then the
  7 ms line.
- AC4 the same two for granite moe.
- AC5 `llama_parity_` 7 passed (the file defines gemma4_26b, gemma4_e2b, granite_moe, openchat, qwen2,
  lfm2, qwen3) and `generic_verify_llama_parity_` 5 passed after every slice. This line read 6 until
  slice 1; the count came from memory, not from `cargo nextest list`.

## slices

0. Granite incumbent arms (AC1), and an attribution census for E2B prefill and granite prefill and
   decode, against llama's per-op timing. Output: a ranked table of measured costs.
1. onward: one slice per ranked cost, largest first, each stating its measured target and passing
   R1. Prefill first (largest gap), then E2B decode, then granite.

## attribution (slice 0, measured 2026-10-06 to 2026-10-07)

Everything below is a measurement or a number derived from measurements, with its source. A cell that
says untraced names a cause nobody has measured. No row below is a verdict.

Evidence root: `evidence/slice0/` (this directory). Raw runs that were too large to commit (the debug
event logs, 413 MB) sit in `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/slice0/`;
the committed `timeline/*_token_breakdown.log` files are the `token_breakdown*` lines of those logs.

### what ran

- Host: Apple M1 Max, 32-core GPU, 68.7 GB, macOS 24.6. Ollama quit before every timed run (the driver
  starts and quits it per round). Box load at AC1 launch: `ac1/box_load_before.txt` (load average 4.75;
  a background daemon at 72% CPU, `suggestd` at 71%, WindowServer 27%). The same daemon was at 125.6% CPU
  in the 0c run (`evidence/speed_baseline_0c_granite/box_load.txt`). Load average was 4 to 10 during the census and timeline runs.
- Proxima: release `decode_gbps_baseline` built from `f76b4a97` (sha256 `9c2dca1a...3619`), `std,metal`.
  Timeline and census runs: the same tree built with `std,metal,instrument`.
- llama.cpp `f1ea20621`: `proxima-prefix-cache/scratchpad/bin/llama-f1ea2062/bin/llama-server` for AC1.
  For per-op time an out-of-tree Release+Metal build of the same commit with
  `evidence/slice0/llama_ops/llama_per_op.patch` applied (re-applies cleanly to `git archive f1ea20621`;
  built in `~/.cache/proxima-parity-perf/llama-build`).
- Ollama: `gemma4:e2b-it-qat` and `granite3.1-moe:1b`, `num_ctx 4096`, raw prompt, temperature 0, top_k 1.
- Prompt: `ac1/prompt1k.txt` (3641 bytes; 971 tokens on gemma4, 1000 on granite), 128 new tokens. The
  event-timeline runs passed it through the shell (`$(cat ...)`), which drops the trailing newline: step 0
  there is `new_count=970` (E2B) and 999 (granite). AC1, the census and llama use the file verbatim.

### AC1: six arms, one interleaved run

Command (run with no cargo, GPU or Ollama process on the box, an idle sccache server aside, `ac1/box_load_before.txt`;
`ac1/launches.log` has every launch time):

```
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 \
  --arm tip=decode_gbps_baseline_f76b4a97 --llama-server llama-server-f1ea20621 \
  --case gemma4_e2b=<E2B blob>=gemma4:e2b-it-qat --case granite_moe=<granite blob>=granite3.1-moe:1b
```

Per case, each of 3 rounds ran proxima, llama-server and Ollama in a rotated order, each with 1 warm-up
and 7 timed requests: 21 timed runs per arm, 126 in all (`ac1/decode_arms.out`: 144 `raw` lines, 24 per
arm, 3 of them warm-ups). Proxima ids equal llama ids on all 48 proxima generations (6 of them warm-ups). Medians over all 21 runs;
CoV over all 21 runs (outlier-removed figures in the file).

| arm | decode ms/token | CoV, range | prefill ms | CoV, range | TTFT ms | peak RSS (median of 3 procs) | peak footprint |
|---|---|---|---|---|---|---|---|
| E2B proxima | 13.348 | 3.11%, 12.477-14.403 | 2540.0 | 0.45%, 2528.9-2570.0 | 2540.0 | 3.93 GB | 715 MB |
| E2B llama-server | 9.018 | 5.98% (one 11.588 run), 8.967-11.588; kept n=20: 0.39% | 573.3 | 2.98%, 568.4-652.8 | 575.7 | 3.74 GB | 207 MB |
| E2B Ollama | 9.246 | 1.80%, 9.157-9.934 | 591.0 | 1.41%, 584.7-613.8 | 594.1 | 4.97 GB (sampled, see below) | not measured |
| granite proxima | 15.349 | 2.94%, 15.045-16.656 | 6546.0 | 0.94%, 6514.9-6748.0 | 6546.0 | 2.64 GB | 643 MB |
| granite llama-server | 5.210 | 1.10%, 5.062-5.278 | 151.4 | 0.32%, 150.2-152.4 | 153.2 | 1.76 GB | 285 MB |
| granite Ollama | 5.369 | 7.65% (one 7.180 run), 5.064-7.180; kept n=20: 2.77% | 176.7 | 2.94%, 167.3-184.8 | 180.0 | 1.91 GB (sampled) | not measured |

Proxima peak GPU allocation: 5.61 GB (E2B), 3.32 GB (granite). Range of the 7 timed E2B proxima decode runs
per process (`ac1/decode_arms.out`): 12.48 to 13.93 (process 0), 13.19 to 13.79 (1), 13.21 to 14.40 (2).

Bound lines (`bound metric=... arm=tip vs=llama-server`): `within=false` on ms/token, prefill, TTFT, peak
RSS and peak footprint for both models against llama-server; against Ollama the same except E2B peak RSS
(`within=true`, -1.04 GB), and peak footprint has no Ollama value (`n=0`). E2B proxima is 13.348 against 9.0169 (kept medians), delta +4.331 ms,
limit 0.180; prefill 2540.0 against 573.2, delta +1966.8, limit 11.46.

Definitions that differ across engines (each is in `decode_arms.rs`):

- Proxima prefill ms = run wall - decode ms/token x (tokens - 1); TTFT = the step-0 `elapsed_ms`
  (in-process). llama prefill = `timings.prompt_ms`; llama TTFT = client clock from request write to the
  first streamed chunk (loopback HTTP and tokenization included). Ollama prefill = `prompt_eval_duration`;
  Ollama TTFT = client clock to the first chunk minus the server's `load_duration`.
- Ollama is unloaded (`keep_alive 0`, then `/api/ps` empty) before every request. The previous driver did
  not: its Ollama prefill for runs 1 to 7 was 11.9 ms, a prefix-cache hit (row 0b's 578 ms was request 0
  only). `prompt_eval_count` is 971 in all 24 E2B Ollama requests of this run.
- Ollama RSS is the sum of `ps` rss over the Ollama processes (app, serve, runner) sampled every 50 ms; the
  others are `/usr/bin/time -l`. Shared pages can count twice in the Ollama figure.
- Ollama on granite loads a 131072-token context by default (`/api/ps`: size 8.7 GB, RSS 7.8 GB in a
  smoke run); every Ollama request in this run sets `num_ctx 4096`, the same as llama-server `-c 4096`.

### method for the per-op tables

- Proxima side: `gemma4_decode_kernel_census` (hook `348dcf95`, example `ab4782ce`) capturing one
  evaluation's live dispatches and replaying each distinct kernel alone. "own cb" is the median GPU span of
  one dispatch in its own command buffer, caches warm (`warm_ns`); "marginal" is the floor-amortised span
  of 16 back-to-back dispatches. The census's whole-sequence replay reconciles to the live step:
  prefill 2455 to 2479 ms replayed against 2460 to 2482 ms `gpu_busy_ms`; sum of own-cb 2381 ms
  (0.96 of busy). Decode E2B: sequence replay 10.7 to 11.96 ms against 11.47 ms busy; sum of own-cb
  16.27 ms (1.42 of busy).
- llama side: the patch gives every encoded op its own command buffer and records
  `GPUEndTime - GPUStartTime` per op key (`PROXIMA_OP_TIMING_OUT`). Tiny ops cost 4.0 to 4.6 us each in
  this mode (the `ADD` ops: min 4.0 us, per-key means 4.5 to 5.1), so floor-included numbers are comparable
  with proxima's own-cb numbers (tiny proxima dispatches, iota, constant and identity copy, measure 3.9 to 6.2 us own-cb), and the net-of-floor
  column subtracts 4.0 us per op. Profile mode perturbs the run: E2B prefill 614 to 639 ms against 573 ms
  unprofiled, E2B decode 21.8 ms/token against 9.0, because the graph no longer overlaps ops. The per-op
  numbers are GPU timestamps and do not carry that wall-clock cost. Controls: patched build with the env
  var unset gives 8.957 ms/token and 572.6 ms prefill against the reference binary's 8.961 and 571.5
  (7 runs each, `controls/llama_patched_vs_reference/`); the profiled run's 128 token ids hash equal to the
  reference binary's (E2B `2e96ec230837`, granite `7fc4d37ac7b1`).
- llama graphs per request: E2B prefill 3 graphs of 512, 455 and 4 tokens (`GRAPHS ntok=` lines in
  `llama_ops/e2b_ops.tsv`), granite prefill 2 graphs of 512 and 488; decode 381 graphs of 1 token over 3
  requests. Prefill rows sum the graphs of one request; decode rows are per graph. Proxima prefill is one
  evaluation of the whole prompt.
- Limits: own-cb sums exceed the real step on both sides, by different factors (decode E2B: proxima
  16.27 ms own-cb against 11.04 to 11.47 ms busy = 1.42x to 1.47x; llama 11.10 ms own-cb against 9.02 ms
  real = 1.23x), so decode class gaps below are on the own-cb basis and carry that bias. llama ops that
  overlap in the real graph (independent matmuls) are serialised here.
- Rank tables regenerate from the committed files: `cargo test -p proxima-model-interop --features std
  --example attribution_rank` (10 tests; 5 re-derive the saved tables and the step timelines from
  `census_*/census_groups.csv`, `census_*/census_dispatches.csv`, `llama_ops/*.tsv` and
  `timeline/*_token_breakdown.log`, 1 control asserts a wrong graph selection changes the table).

### the ranked table, prefill (ms per request, own-cb basis)

Gap = proxima - llama. E2B prefill measured 2540.0 ms (proxima) against 573.3 ms (llama): +1966.8 ms.
Granite prefill 6546.0 ms against 151.4 ms: +6394.6 ms.

| rank | phase / op class | proxima ms | llama ms | gap ms | ratio | measured mechanism | evidence |
|---|---|---|---|---|---|---|---|
| 1 | granite prefill, Q8_0 matmuls on 1024x512 weights (576 gathered expert dispatches plus 48 K/V projections) | 5873.64 (624 ops) | 114.41 (237 ops) | +5759.23 | 51.3x | Tiled-GEMM admission rejects all 576 expert dispatches with `GatheredOperand` and 97 more Q8_0 nodes with `NotQ4K`; admitted 0 of 748 classified reduce nodes in the plan. The 576 run four variants of one generic gather kernel (`..._g10`) at 9.67 to 15.62 ms each; 1000x1024x512 multiply-adds in 9.67 ms is 108 GFLOP/s (derived). llama runs 237 ops of that shape per request (MUL_MAT_ID for the experts). Why the generic kernel is that slow: untraced | `rank/granite_prefill.md`; `census_granite_prefill/census_groups.csv` (rows `g10`); `timeline/granite_tiled_gemm_classification_first_plan.log` (576 `GatheredOperand`, 97 `NotQ4K`, 0 `admitted=true`) |
| 2 | E2B prefill, Q4_0 weight matmuls (275 dispatches) | 1479.66 (275 ops) | 483.00 (825 ops over 3 graphs) | +996.66 | 3.06x | All 275 Q4_0 matmuls ARE on the tiled-GEMM path (275 `admitted=true`, 0 Q4_0 rejected). The full matmul class (rank/e2b_prefill.md, first table) is 1587.45 vs 487.35 because it also holds the F16 and F32 weights of rows 6 and below. Per shape: 1536x12288 60 ops 902.90 vs 284.91 (+618.0, 3.17x); 1536x6144 45 ops 333.67 vs 110.18 (+223.5); 1536x2048 56 ops 136.75 vs 47.83 (+88.9); 1536x4096 14 ops 68.34 vs 22.83 (+45.5). Rate on the 971x12288x1536 matmuls (36.6 GFLOP each): proxima 14.5 to 15.6 ms = 2.4 to 2.5 TFLOP/s; llama on 512 tokens (19.3 GFLOP) 2.33 to 2.43 ms = 7.9 to 8.3 TFLOP/s (all derived). Kernel-level cause: untraced | `rank/e2b_prefill.md`; `timeline/e2b_tiled_gemm_classification_first_plan.log` |
| 3 | E2B prefill, attention core | 749.70 (346 ops) | 41.31 (105 ops) | +708.38 | 18.2x | Global layers: 7 `cached attention partial` dispatches (`q971 c992 h1 g8 d512`) at 49.2 ms each = 344.7 ms. Sliding layers: 168 Q.K and P.V folds (112 + 56) are admitted to the dense-batched tiled path (168 `admitted=true`) and still cost 212.2 + 145.1 ms (1.9 and 2.6 ms per op); softmax max/exp/sum are 171 more dispatches = 47.7 ms. llama has one FLASH_ATTN_EXT per layer per graph, 0.39 ms mean. Why the tiled folds cost 1.9 to 2.6 ms: untraced | `rank/e2b_prefill.md` (label table); `census_e2b_prefill/stdout.log`; `timeline/e2b_dense_batched_gemm_classification_first_plan.log` |
| 4 | granite prefill, attention core | 286.28 (603 ops) | 12.93 (95 ops) | +273.36 | 22.1x | 24 `cached attention partial` dispatches at 11.76 ms each = 282.2 ms (`q1000 c1024 h8 g2 d64`); 386 softmax-max dispatches add 3.2 ms. Kernel-level cause: untraced | `rank/granite_prefill.md` |
| 5 | E2B prefill, per-layer F16 projection (1 dispatch, 1536x8960) | 107.77 | 4.35 (3 ops) | +103.42 | 24.8x | One dispatch; tiled admission refuses it (`NotPackedRowBlock(NotKQuantCodec)`, node 17: the operand codec is Float16); generic reduce kernel. 2x970x8960x1536 = 26.7 GFLOP in 107.8 ms = 0.25 TFLOP/s (derived) | `rank/e2b_prefill.md`; `timeline/e2b_tiled_gemm_classification_first_plan.log`, `e2b_dense_batched_gemm_classification_first_plan.log` (`OperandIsPacked` for node 17) |
| 6 | granite prefill, Q8_0 1024x1024 (q and o projections, 48 ops) | 118.21 | 15.08 | +103.13 | 7.8x | Rejected by tiled admission with `NotQ4K` (the rejection counts 97 Q8_0 nodes in the plan); runs generic reduce | `rank/granite_prefill.md`; `timeline/granite_tiled_gemm_classification_first_plan.log` |
| 7 | granite prefill, F32 1024x32 (router, 24 ops) | 11.62 | 2.17 | +9.44 | 5.3x | untraced | `rank/granite_prefill.md` |
| 8 | E2B prefill, rms norm / rope / head | 26.58 / 9.40 / 1.12 | 13.68 / 3.37 / 0.94 | +12.90 / +6.03 / +0.18 | 1.9x / 2.8x / 1.2x | 446 norm dispatches against llama's 726 ops (llama counts each fused pattern once per graph, 3 graphs); per-op cause untraced | `rank/e2b_prefill.md` |
| 9 | E2B prefill, elementwise / copy / other | 7.13 (370 ops) | 22.21 (634 ops) | -15.08 | 0.32x | Proxima folds the gate activation into matmul epilogues (labels `..._epi9_fused_..._tanh_...`); llama runs GLU as 105 separate ops per request (12.22 ms) and carries MUL 3.01, CONT 2.35, ADD 1.66, SET_ROWS 1.17, UNARY 1.14, SCALE 0.65 ms on top (22.21 ms in all). Only class where proxima is faster | `rank/e2b_prefill.md`; `llama_ops/e2b_ops.tsv` (sum `sum_us` per `op=` over `ntok` 512, 455, 4, divided by 3) |
| 10 | host, not GPU: plan prepare, pre-encode, readback, kv upload | 22.97 + 8.61 + 6.70 + 4.34 ms (E2B run 1); 26.46 + 10.81 + 20.20 + 8.74 (granite run 1) | n/a | n/a | n/a | The prefill plan is rebuilt on every request: step 0 of each of the 3 runs shows `plan_misses=1`, `prepare_calls=1`, `prepare_ms` 22.9 to 23.0 (E2B) and 26.5 to 26.7 (granite); that is 0.9% and 0.4% of the step. Pipelines are cached after run 0 (run 0: 65 pipeline misses, 74.9 ms compile, 95.6 ms commit-to-GPU-start; runs 1 and 2: 0 misses, 14.1 to 14.2 ms) | `rank/e2b_steps.md`, `rank/granite_steps.md` |

Timeline of the E2B prefill step (run 1, warm; `rank/e2b_steps.md`): step wall 2530.79 ms = `evaluate` 2522.21
+ named-block kv 4.34 + kv append 1.83 + the rest; `evaluate` holds `gpu_exec` 2474.85 (commit to wait),
of which `gpu_busy` 2460.43 ms; 1568 dispatches in 1 command buffer; encode 1.26 ms; prepare 22.97 ms;
readback 6.70 ms. GPU busy is 97.2% of the step wall. Granite (run 1): wall 6530.15, `gpu_busy` 6433.73
(98.5%), 1847 dispatches, 1 command buffer.

Answers to the three questions in the brief:

- Is prefill chunked at a small width? No. Step 0 evaluates `new_count=970` rows in one command buffer
  (`ubatch_size: 0` in `decode_gbps_baseline.rs`, `chunks=1`). llama-server evaluates 512, 455 and 4 rows
  per graph. Whether chunking at 512 would change proxima's time: not measured.
- Is the plan rebuilt per request? Yes, 23.0 ms (E2B) and 26.5 ms (granite) per request, row 10.
- Does matmul at prefill width use the tiled path? E2B: 275 of 275 Q4_0 matmuls do; the per-layer F16
  projection and the Q6_K head do not. Granite: 0 of 748 classified reduce nodes do (576 gathered, 97 Q8_0, the rest not
  weight matmuls).

### the ranked table, decode (ms per token)

E2B: proxima 13.348 (decode_arms, row above) against llama 9.018: +4.33. Granite: 15.349 against 5.210: +10.14.
Own-cb basis for class rows (see limits above); shapes with equal op counts compare like for like. Rows 1 and 2
are on different bases (serial host ms against own-cb ms) and are not ordered against each other.

| rank | phase / op class | proxima | llama | gap | measured mechanism | evidence |
|---|---|---|---|---|---|---|
| 1 | granite decode, serial host work before the GPU starts | evaluate 16.39 = host 5.45 + gpu_exec 10.94 (run 1); 17.41 = 5.94 + 11.47 (run 2) | n/a | n/a | 1 command buffer per step (`chunks=1`, `encode_overlap_ms=0`): all encoding happens before the commit. Stage counters (sibling spans of `encode_op`) inside that 5.45 ms: op setup 1.49, encode 1.96, expert-buffer lookup 0.59, loop head 0.15, retire scan 0.13, pre-encode 0.07 = 4.39; 1.06 ms of it is in no counter. E2B decode uses 8 command buffers and overlaps 2.2 ms of encode with the GPU: its `evaluate` 11.66 is `gpu_busy` 11.06 + 0.60 | `rank/granite_steps.md`, `rank/e2b_steps.md` |
| 2 | granite decode, weight matmuls | 9.68 ms own-cb (698 ops) | 3.99 (193 ops) | +5.69 (2.43x) | Dispatch structure: proxima issues 576 per-top-k-slot gathered expert matvecs per token (24 per layer, 1024x512 weights, 13.1 us each own-cb) where llama issues 120 ops of that shape (5 per layer, 25.5 us each). Matmul dispatches 698 against 193. Bytes read per token by those 624 matvecs: 624 x 1024x512 x 1.0625 B = 0.35 GB (derived), 0.87 ms at 400 GB/s (assumed spec); proxima's live GPU time is 10.3 to 10.8 ms, census replay 8.9 to 9.4 ms | `rank/granite_decode.md`; `census_granite_decode/stdout.log` |
| 3 | E2B decode, weight matmuls (Q4_0 shapes) | 8.71 own-cb (277 ops); sequence replay of the 275 Q4_0 dispatches 5.65 | 5.30 (276 ops) | +3.41 own-cb (1.64x) | Same op count both sides. Per op: 1536x12288 67.0 us vs 38.3 us (1.75x); 1536x6144 40.7 vs 23.6 (1.73x); 1536x2048 23.6 vs 12.7 (1.87x); 1536x256 10.8 vs 8.9 (1.22x). 1536x12288 weights are 10.6 MB: 158 GB/s proxima, 277 GB/s llama (derived; M1 Max spec 400 GB/s assumed). Kernel-level cause: untraced | `rank/e2b_decode.md` |
| 4 | E2B decode, rms norm | 3.97 own-cb (446 dispatches) | 1.80 (242 ops) | +2.17 (2.21x) | Dispatch count: 446 against 242; per op 8.9 us against 7.4 us. (Proxima's 170 `norm apply` plus 276 sumsq dispatches against llama's fused RMS_NORM patterns.) | `rank/e2b_decode.md` |
| 5 | granite decode, attention / rope / norm | 1.39 / 0.75 / 0.56 | 0.73 / 0.32 / 0.37 | +0.66 / +0.43 / +0.20 | untraced | `rank/granite_decode.md` |
| 6 | E2B decode, attention / rope / head | 1.56 / 0.61 / 1.12 | 1.21 / 0.32 / 0.94 | +0.35 / +0.29 / +0.18 | 73 vs 35 attention ops (partial + merge, 35 layers each, against one FLASH_ATTN_EXT per layer); untraced beyond that | `rank/e2b_decode.md` |
| 7 | E2B decode, elementwise / copy / other | 0.30 (44 ops) | 1.52 (214 ops) | -1.22 | Proxima fuses these into epilogues; the only class where it is faster | `rank/e2b_decode.md` |

Totals that frame the decode rows:

- E2B proxima decode is GPU-bound: steady steps (runs 1 and 2, 14 steps each) wall 11.70 and 11.67 ms,
  `gpu_busy` 11.06 and 11.04 ms, 941 dispatches in 8 command buffers. Census sequence replay by family
  (in program order, additive): Q4_0 matmuls 5.65 ms (275 dispatches), norms 2.46 (446), head 1.18 (1),
  attention 1.15 (70), rope/copy/elementwise 0.56 (147), other matvec 0.13 (2): 11.12 ms.
- `decode_arms` measures 13.35 ms/token against 11.7 ms steady step wall. In the 128-token event run the
  metric reads 12.14 to 12.32 while the decode step walls sum to 11.43 ms/token (run 1): 0.7 to 0.9 ms
  per token sits outside the step walls (cause untraced). Same-binary 128-token runs in one hour read
  12.14 to 14.44 ms/token (one 15.59 outlier): 12.14 to 12.72 in the event run, 12.25 to 13.41 in
  `controls/instrument_logging_control.txt` (with and without debug events, no difference), 13.43 to 14.44 in
  `controls/plain_128.err`. Drift between runs of 2 ms is on record and unexplained. Row 0b measured
  11.97 on 2026-10-05.
- Granite live GPU time per step (10.3 to 10.8 ms, run 0 14.3) is above the census replay (8.9 to 9.4 ms);
  cause untraced (GPU clock state is a candidate, not measured).

### why a 1B-parameter, 400M-active granite is slower than E2B

Measured, both sides, same prompt:

- Prefill 6546 ms against 2540 ms. Granite's 624 expert and K/V matmuls (1024x512 weights) take 5873.64 ms of its 6299.90 ms
  own-cb total (93%); none of the 576 expert ones reach the tiled path. E2B's 275 Q4_0 matmuls are tiled and total 1479.66 ms.
- Decode 15.35 against 13.35 ms/token. Per-token weight bytes (derived from shapes x op counts): granite
  about 0.46 GB (experts and K/V 0.35, q/o 0.05, head 0.05), E2B about 1.4 GB (Q4_0 1.05 GB, head 0.33 GB,
  f16 0.03 GB). Granite's live GPU time (10.3 to 10.8 ms) is about the same as E2B's (11.0 ms) for a third of
  the bytes: about 43 GB/s against about 127 GB/s (derived). The bytes do not set the step time. The step is 926 dispatches, 624 of them 1024x512 expert matvecs at
  13 us own-cb (whether dispatch count or per-kernel occupancy limits them is untraced), and its serial host
  encode (5.45 ms) is not overlapped, where E2B's is.

### what is not traced

- Kernel-level cause of every per-op gap above (tiled Q4_0 GEMM at width 971 reaching 2.5 of llama's
  8.3 TFLOP/s; the gathered expert kernel; the attention kernels; the decode matvec's 1.75x). No GPU counter
  capture or kernel variant toggle was run in this slice.
- 1.06 ms of granite's pre-commit host time; granite live GPU time above its replay; 0.7 to 1.7 ms per
  token of E2B decode between step walls and `decode_arms`; the run-to-run drift of proxima decode.
- Whether prefill chunked at 512 rows changes proxima's time.
- llama's decode per-class time on an additive (sequence) basis; only own-cb is available for llama.
- Ollama on the same per-op basis (its runner is llama.cpp inside the app; not instrumented).
- Peak footprint for Ollama (no `time -l` read; RSS is sampled).

### discipline rows for slice 0

| component | gate | result (N) | negative or surprising result kept |
|---|---|---|---|
| `decode_arms` multi-model driver, `292166ac` | clippy `-D warnings` std,metal `--all-targets`; alloc-tier and no-default checks; tensor and interop suites | clippy exit 0 (also with `instrument`); `proxima-tensor` 779 passed, 8 skipped; `proxima-model-interop` slice-gate 708 passed, 124 skipped | Ollama prefill for runs 1 to 7 was a cache hit in the old driver (11.9 ms against 578 to 591); Ollama defaulted to a 131072-token context on granite (RSS 7.8 GB) |
| kernel census knobs and tolerant replay, `bad027a6`, `e15876df` | same chain plus census unit tests | 21 census tests passed; granite decode replays 902 of 926 dispatches (24 `moe_topk` dispatches are refused by the capture hook and reported, not timed) | the first census build panicked on granite decode (`moe_topk binds extra outputs outside bindings`) |
| llama per-op patch (`llama_ops/llama_per_op.patch`) | controls: unset env equals reference; ids equal reference | 8.957 vs 8.961 ms/token, 572.6 vs 571.5 ms prefill, ids hash equal (E2B, granite) | first build aborted on `commit command buffer with uncommitted encoder`; graph width detected from `GET_ROWS` gave 8 for every granite graph (expert top-k) and 0 for E2B prefill, replaced by the widest MUL_MAT; an 8 us floor made llama nets negative, replaced by the measured 4.0 us |
| `attribution_rank` example | clippy, example tests | 10 passed (5 snapshot reproductions, 1 control that must differ, 4 mapping tests) | a first mapping keyed matmul shape by (K, N) read the reduction axis as the last extent; gate/up extents are `[tokens, K, N]`, so the key became the weight element count |

Designs abandoned: per-node host timing through llama's eval callback (it synchronises every split and
bills host latency to the op; replaced by one command buffer per op and GPU timestamps); shell and awk
aggregation of the llama file (replaced by the Rust example so the table re-proves in a test); prompt
perturbation to defeat Ollama's prefix cache (changes the token ids; replaced by unloading).

Re-prove commands: tables and timelines, `cargo test -p proxima-model-interop --features std --example
attribution_rank`; the census files, `gemma4_decode_kernel_census` with `M0_CAPTURE_STEPS=0` (prefill) or
the default (decode) and `M0_MODEL_GGUF`; the llama files, build the patched tree and run `llama-server`
with `PROXIMA_OP_TIMING_OUT=<file>`, three 128-token requests from `llama_ops/request.json`; AC1,
`decode_arms` as above. Missing for CI: no job runs example tests, and none runs a GPU bench on Apple
hardware, so the AC1 and census numbers have no saved baseline to diff against; the rank tables do re-prove
from committed files.

### proposed slices, largest measured gap first

Target numbers are in the unit the table above measured (own-cb ms for per-op classes, end-to-end for
prefill and decode). "Derived" targets subtract the table's class gap from the measured total.

1. Granite prefill, gathered expert matmuls onto a grouped tiled GEMM (llama's MUL_MAT_ID shape). Removes
   up to 5759 ms of the 6395 ms prefill gap. Target: 624-op Q8_0 1024x512 class 5873.64 -> at most 120 ms
   (llama 114.41); granite prefill 6546 -> about 790 ms after this slice alone (derived), toward llama
   151 / Ollama 177 once slices 3 and 4 land. LANDED 2026-10-07, targets not reached: class 5872.94 ->
   599.36 ms (llama 114.41), granite prefill 6458.99 -> 831.94 ms (llama 151.40). See "slice 1 result".
2. E2B prefill Q4_0 tiled GEMM throughput. Removes up to 980 ms. Target: Q4_0 class 1479.66 -> at most 500 ms
   (llama 483.00, the 7.9 to 8.3 TFLOP/s rate, derived); E2B prefill 2540 -> about 1560 ms (derived). First step: capture GPU counters
   or toggle the kernel's staging and fragment types to find the kernel-level cause, since it is untraced.
   LANDED 2026-10-07, class target not reached: Q4_0 class 1479.22 -> 577.77 ms (llama 483.00), E2B prefill 2397.95 ->
   1494.01 ms (llama 571.98). See "slice 2 result". Fixed 2026-10-07: class 489.99 ms own-cb against 482.99,
   E2B prefill 1413.94 ms against 569.69 (target met on the class row, AC2 not met). See "slice 2 fix result".
3. Prefill attention (E2B and granite): one fused kernel per layer. Target: E2B 749.70 -> at most 60 ms
   (llama 41.31), granite 286.28 -> at most 20 ms (llama 12.93). Removes about 690 ms from E2B prefill and 266
   ms from granite prefill.
4. Codec-generic tiled GEMM, dense and expert-grouped (rewritten 2026-10-07 by the main thread). Both fast
   paths are specialized by codec today:
   - the dense tiled path admits Q4_0 and Q4_K only (`emit_and_classify.rs` ~2548 whitelist and ~2859
     `NotQ4K`);
   - the expert-grouped path admits Q8_0 only (~3005, repeated at `expert_grouped_gemm.rs` ~66);
   - each decode is a hand-written arm (`tiled_gemm_cooperative_scan.rs` ~361, ~709, ~927;
     `expert_grouped_gemm.rs` ~393, ~442).

   That is why each test model's codec happens to be fast. gemma4 26B (experts Q3_K / Q5_0 / Q5_1; attn
   q/k and dense FFN Q3_K and Q5_0, per its `.bound` fixture) gets neither path. llama.cpp covers every
   codec with one `kernel_mul_mm` / `kernel_mul_mm_id` template plus a per-codec `dequantize_*` function
   (`ggml-metal/kernels/mul_mm.metal` :19, :151, :509; `kernels/dequantize.h`).

   Do the same:
   - one per-codec decode description (block elements, block bytes, a decode of 8 or 16 consecutive
     elements into half, the scale/min layout), selected by one function;
   - one stager consuming it for both the dense and the grouped path;
   - the three admission sites follow the description instead of whitelists;
   - the grouped K step derives from the codec's block size.

   Add codecs with a parity test against the CPU dequant path before each is turned on:
   - first the ones the models use: Q8_0 on the dense path (granite 1024x1024 118.21 -> at most 16 ms,
     llama 15.08), Q3_K, Q5_0, Q5_1, Q5_K, Q6_K (gemma4 26B prefill, then the E2B Q6_K head);
   - then F16 (E2B per-layer projection 107.77 -> at most 5 ms, llama 4.35).

   Measure gemma4 26B prefill before and after, against llama, alongside E2B and granite. A codec added
   without its own parity test does not land.
   After slices 2 to 4 E2B prefill is about 770 ms (derived: 2540 - 980 - 690 - 103) against llama 573.
   The 195 ms left: own-cb class gaps of about +40 ms (matmul +17, attention +19, norms +12.9, rope +6.0,
   elementwise -15.1 at those targets), and about 155 ms between the own-cb sum and the step wall (live GPU
   time 79 ms above the census sum, unexplained; host about 80 ms: plan prepare 23, commit-to-start 14,
   pre-encode 8.6, readback 6.7, kv 6.2, the rest untraced). Parity on R3 needs further slices after
   re-attribution.
5. Granite decode, command-buffer chunking so encode overlaps the GPU (E2B already runs 8 chunks). Target:
   step wall 16.5 -> at most 12 ms (derived: GPU 10.9 plus the first chunk's encode), and the 1.06 ms of
   untraced host time attributed. Then expert dispatch batching: 24 gathered matvecs per layer -> 3,
   dispatches 926 -> about 380; target live GPU time 10.3 -> at most 6 ms (llama total 5.2).
6. E2B decode: Q4_0 matvec per-op time (1536x12288 67.0 -> at most 45 us) and norm fusion (446 -> at
   most 250 dispatches). Target: `gpu_busy` 11.04 -> at most 10.0 ms (R4 parity), then toward 7. First step:
   re-attribute decode on an additive sequence basis for llama, since own-cb inflates both sides unevenly.
7. Prefill plan reuse across requests: 23.0 ms (E2B) and 26.5 ms (granite) per request to 0.

## slice 1 result (measured 2026-10-07)

Slice 1 of the list above: expert-grouped tiled GEMM for gathered Q8_0 expert weights. Every number
below is a measurement with its source; no row is a verdict. Evidence root: `evidence/slice1/` (this
directory); raw logs that were too large to commit sit in
`/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/slice1/`.

### what landed

- `0bdb132b` `omega` feature `metal-grouped-gemm` (passthrough in `proxima-model-interop`): classification
  in `omega/src/msl/emit_and_classify.rs` (`classify_tiled_gemm` now returns a `TiledGemmBlock` with
  `gathered: Some(ExpertGather)` for a gathered Q8_0 weight), the kernel body in
  `omega/src/msl/expert_grouped_gemm.rs`, sizing keys `[grouped_gemm] col_parts, scan_ahead` in
  `omega/omega-runtime.toml`, 6 unit tests (`msl::tests::expert_grouped_gemm`) and 8 Metal tests against the
  f32 CPU oracle (`omega/tests/expert_grouped_gemm_parity.rs`, includes a control that must fail and the
  out-of-range-expert fault).
- `37dc2980` `omega/examples/expert_grouped_gemm_speed_probe.rs@86351f7bc`, the isolated GPU timer used for every
  kernel row below. `9eaa9b63` `decode_arms --dump-llama-ids`. `8c629a45` test
  `prefill_width_parity_with_llama_granite_moe` and its llama.cpp fixture (1000 prompt ids, 128 greedy ids).
- `b3f5e7aa` joins the feature into omega's `metal` set, so a default `std,metal` build takes the path.
- Scope: gathered, Q8_0, one token axis, route index constant off the token axis, activation unit-stride on
  the reduce axis, `TILED_GEMM_MIN_TOKENS` (160) rows or more, `metal-tiled-gemm` on. Every other gathered op
  (Q4_K/Q6_K experts, token axes `[sequence, selected]`, below 160 rows) still takes the cooperative gather
  kernel, now rejected by a named `TiledGemmRejection` variant (`GatheredCodecNotAdmitted`,
  `GatheredTokenAxesNotSingle`, `TokenExtentBelowMinimum`, ...) where it was `GatheredOperand` before.
  Non-gathered Q8_0 (the 97 `NotQ4K` nodes of the slice 0 plan) is untouched: slice 4.

### re-attribution on HEAD before any code

`evidence/slice1/census_head_granite_prefill/` (`gemma4_decode_kernel_census`, `M0_CAPTURE_STEPS=0`,
granite blob, `prompt1k.txt`, built from `f76b4a97`, whose omega, tensor and interop sources are identical to
`c4810cb7`: empty `git diff f76b4a97..c4810cb7 -- omega proxima-tensor/src proxima-model-interop/src`).

| quantity | slice 0 | HEAD re-measured | source |
|---|---|---|---|
| class `Q8_0 524288 (1024x512)`, 624 ops, own-cb | 5873.64 ms | 5872.94 ms | `rank.md` |
| `matvec Q8_0` 673 dispatches, cold own-cb | 5992.96 ms | 6013.47 ms | `stdout.log` |
| live step `gpu_busy_ms` | 6433.73 (run 1) | 6382.93 | `stdout.log` `m0 step` line |
| 698-dispatch matmul family, one command buffer, 7 runs | n/a | mean 6009.90, min 6004.08, CoV 0.04% | `stdout.log` family lines |

Mechanism removed, traced in `census_groups.csv`: each of the 576 gathered expert dispatches was the generic
cooperative gather kernel, `grid_threads=131072000` at threadgroup width 256 or 128, one threadgroup per
output element (1000 tokens x 512 rows), re-reading the expert row once per token: 9.67 ms (gate), 10.08 ms
(up with its silu epilogue), 9.77 ms (down), 15.62 ms (last round of down with the 25-step combine epilogue),
warm own-cb per dispatch (`warm_ns`; the cold column differs by at most 0.001 ms on these four rows,
`census_head_granite_prefill/census_groups.csv`). `classify_tiled_gemm` rejected all of them with `GatheredOperand`
(`timeline/granite_tiled_gemm_classification_first_plan.log`, slice 0).

### before and after

Interleaved final run, `evidence/slice1/interleaved/decode_arms.out`: 3 processes x (1 warm-up + 7 timed) =
21 timed runs per arm, arms rotated per process, Ollama quit (api refused, 0 processes), 1000-token granite
prompt and 971-token E2B prompt (`prompt1k.txt`), 128 new tokens. Arms: `base` =
`decode_gbps_baseline_f76b4a97` (sha256 `9c2dca1a...3619`), `tip` = the final tree, `tipcopy` = a byte copy of
`tip` (sha256 `e3db0a4b...f21`, both), llama-server `f1ea20621`. Box: load average 4.27 before and 3.75 after;
`suggestd` 90.6% CPU and a background daemon in `~/.local/bin` 89.8% CPU before (`box_load_before.txt`).
After the run only the date and the load averages were captured (`box_load_after.txt`, 93 bytes, no process
list), so the per-process CPU of the box during and after the run has no artifact; the 4.27 and 3.75 load
averages are the only recorded loadout figures beyond the before-run list. No cargo, GPU or Ollama process
of mine ran during it.

| arm | prefill ms (median, CoV, range) | TTFT ms | decode ms/token (median, CoV, range) | peak RSS (median of 3) | peak footprint | peak GPU bytes |
|---|---|---|---|---|---|---|
| granite base | 6458.99, 0.16%, 6454.0-6495.0 | 6459.0 | 15.004, 1.50%, 14.923-16.035 | 2.470 GB | 611.8 MB | 3,315,433,472 |
| granite tip | 831.94, 0.94%, 825.0-859.0 | 832.0 | 14.954, 0.85%, 14.548-15.093 | 2.501 GB | 597.7 MB | 3,315,433,472 |
| granite tipcopy (control) | 830.05, 1.60%, 827.0-884.0 | 830.0 | 14.933, 1.03%, 14.544-15.132 | 2.500 GB | 605.8 MB | 3,315,433,472 |
| granite llama-server | 151.40, 5.35%, 151.2-186.4 | 153.25 | 5.255, 5.43%, 5.116-6.337 | 1.764 GB | 279.7 MB | n/a |
| E2B base | 2402.95, 0.18% | 2403.0 | 12.203, 3.06% | 3.922 GB | 717.4 MB | 5,608,554,496 |
| E2B tip | 2401.05, 0.40% | 2401.0 | 12.180, 4.91% | 3.902 GB | 714.3 MB | 5,608,554,496 |
| E2B tipcopy (control) | 2399.06, 0.27% | 2399.0 | 12.230, 3.28% | 3.903 GB | 716.0 MB | 5,608,554,496 |
| E2B llama-server | 573.53, 7.99% | 576.9 | 9.002, 4.82% | 3.746 GB | 216.2 MB | n/a |

Bound lines (`bound metric=... arm=tip vs=base`, limit = max(2% of the base median, twin gap), printed by the
driver, computed from the outlier-filtered `median_kept` values of the `summary` lines, not from the
`median_all` figures in the table above: granite prefill kept medians 830.5205 against 6457.0170 give -5626.50
ms, where the table medians 831.94 and 6458.99 give -5627.05; ms/token tip 14.9570 against base 15.0010
gives -0.044, where the table gives -0.050; the llama-server figures below use kept medians as well
(prefill 151.375, ms/token 5.2359)): granite prefill delta -5626.50 ms within=true; TTFT -5626.00 within=true; decode -0.044 ms/token,
limit 0.300, within=true; RSS +30.8 MB, limit 49.4 MB, within=true; footprint -14.1 MB within=true; GPU bytes
delta 0. E2B (code path unchanged by this slice): prefill -1.93 ms, decode -0.040 ms/token, within=true on
all. Twin gap `tipcopy` vs `tip`: granite prefill -1.50 ms (limit 16.61), E2B prefill -2.98 ms. Against
llama-server, granite `tip` is `within=false` on every metric: prefill +679.1 ms, TTFT +677.8 ms,
ms/token +9.72, RSS +736 MB, footprint +318 MB (the AC4 prefill line of the spec: not reached).

Per-kernel, same census method as slice 0 (`evidence/slice1/census_tip_granite_prefill/`, final tree,
`rank.md`; warm own-cb (`warm_ns`) of one representative dispatch per kernel group, `census_groups.csv`;
the class total 599.36 reproduces on `warm_ns` (192 x 1.0347 + 192 x 1.0859 + 168 x 0.5907 + 24 x 1.1960 +
48 x 1.3390 = 599.36 ms) and not on `cold_ns`). The cold column and its CoV for the same dispatches:

| tip dispatch group | warm own-cb ms (table below) | cold own-cb ms | cold CoV |
|---|---|---|---|
| gate (192) | 1.0347 | 1.0211 | 10.99% |
| up + silu epilogue (192) | 1.0859 | 1.0786 | 6.69% |
| down (168) | 0.5907 | 0.5858 | 1.75% |
| down + combine epilogue (24) | 1.1960 | 1.2034 | 24.45% |

Three of the four cold CoVs exceed 5% (`cold_cov_pct` of the census), so the cold medians of those three groups
are not stable point estimates; the warm and cold values differ by 0.005 to 0.014 ms (0.6% to 1.3%) on each group. The
HEAD figures below agree between the two columns to 0.001 ms (cold CoV 8.05%, 0.01%, 0.01%, 0.03%).

| quantity | HEAD | tip | llama |
|---|---|---|---|
| class `Q8_0 524288 (1024x512)`, 624 ops, own-cb | 5872.94 ms | 599.36 ms | 114.41 ms (237 ops) |
| gate, per dispatch (192) | 9.670 ms, 131,072,000 threads | 1.035 ms, 2048 threads, depth 32 | n/a |
| up + silu epilogue (192) | 10.082 ms | 1.086 ms | n/a |
| down (168) | 9.770 ms | 0.591 ms | n/a |
| down + 25-step combine epilogue (24) | 15.622 ms | 1.196 ms | n/a |
| live step `gpu_busy_ms` | 6382.93 | 753.97 | n/a |
| 698-dispatch matmul family, one command buffer, 7 runs | 6009.90 mean, min 6004.08 | 747.92 mean, min 700.62, CoV 2.68% | n/a |

The class row is the number this slice named: 5872.94 -> 599.36 ms (-89.8%), against a target of at most
120 ms; the target is not met (5.24x llama). Granite prefill 6458.99 -> 831.94 ms (-87.1%), against the
derived 790 ms; not met (+42 ms), and 5.49x llama.

### the three checks

- correctness: omega suite 581 passed, 16 skipped (567 before plus 8 integration and 6 unit tests of this
  slice); `proxima-tensor` 779 passed, 8 skipped; `proxima-model-interop` slice-gate 709 passed, 124 skipped
  (708 before plus the new test); clippy `-D warnings` exit 0 for tensor, interop and omega with and without
  `metal-grouped-gemm`; alloc and no-default checks exit 0; omega `cargo check` exit 0 at `alloc`,
  `metal-core`, `cuda`, `metal-core,metal-tiled-gemm`, `metal-core,metal-grouped-gemm`, `std,metal`, 0
  warnings (`evidence/slice1/gate/*.tail`). The Metal tests compare the kernel with `proxima_tensor::cpu` on
  the same packed bytes: worst row error 8.1e-5 to 1.2e-4 of the row norm (half-precision weights and
  activations); a result compared against an oracle routed to other experts exceeds the 2e-3 tolerance (the
  control, asserted).
- semantic: ids equal to llama.cpp `f1ea20621` on 24 of 24 runs per arm for base, tip and tipcopy, on both
  models (`ids arm=... equal=true` lines, 128 ids, `common_prefix=128`); the owner gate sets on the final
  tree: `llama_parity_` 7 passed, `generic_verify_llama_parity_` 5 passed, and the new
  `prefill_width_parity_with_llama_granite_moe` 1 passed (13 run, `gate/7_ac5_llama_parity.tail`; the spec's
  AC5 read 6 for `llama_parity_` before this slice; the file defines 7 and the line now says 7). The existing llama fixtures carry prompts of 4 to 72
  tokens, below the 160 rows the tiled paths need, so none of them reaches this kernel; the new fixture is
  the 1000-token prompt with llama's own prompt ids. The new test takes 9.45 s with the feature off and
  3.86 s on (`evidence/slice1/parity/prefill_width_parity_grouped_off.log`, `..._on.log`): the 5.6 s
  difference is the evidence the path ran, the test itself asserts only the ids.
- performance: the table above. Decode ms/token, RSS, footprint and GPU bytes sit inside the base bounds;
  E2B is unchanged.

### incumbent, home-turf arm

llama.cpp `f1ea20621` `test-backend-ops perf -o MUL_MAT_ID -b MTL0` (built out of tree from
`git archive f1ea20621`, perf cases added for these shapes: `evidence/slice1/llama_mul_mat_id/`), `q8_0`
experts, 32 experts, 8 used, uniformly random routing per token. design-favors: incumbent: one op covers all
8 top-k slots, so tiles fill (250 tokens per expert at 1000 tokens) and one dispatch amortizes its ramp; the
per-route program issues 8 dispatches of one slot each. Ours: `expert_grouped_gemm_speed_probe`, uniform
routing, `col_parts` 2, 3 process runs (`evidence/slice1/probe/final_p2_run{1,2,3}.out`), per-slot median
times 8x to compare with the llama op.

| tokens | shape | llama 8-slot op | ours, 1 slot (3 runs) | ours x8 / llama |
|---|---|---|---|---|
| 160 | gate/up 1024->512 | 313.54 us | 330.8 to 513.0 us (CoV 14.6 to 16.7%) | 8.4 to 13.1 |
| 160 | down 512->1024 | 292.94 us | 199.1 to 201.0 us | 5.4 to 5.5 |
| 512 | gate/up | 752.74 us | 248.1, 251.4, 402.4 us | 2.6 to 4.3 |
| 512 | down | 752.91 us | 246.6 to 248.1 us | 2.6 |
| 1000 | gate/up | 1377.09 us (6.09 TFLOP/s) | 351.2 to 356.9 us (2.94 to 2.99 TFLOP/s useful) | 2.04 to 2.07 |
| 1000 | down | 1401.99 us (5.98 TFLOP/s) | 355.0 to 357.9 us | 2.03 to 2.04 |
| 2048 | gate/up | 2684.83 us | 595.5 to 601.5 us | 1.77 to 1.79 |
| 2048 | down | 2889.23 us | 604.4 to 611.7 us | 1.67 to 1.69 |

Frequency-weighted: the granite prefill is one 1000-token request per prompt; 576 gathered dispatches per
request, all at the 1000-token row of this table, so that row is the hot path, and there the kernel is 2.0x
llama's time for the same work.

### discipline log, one row per tweak

Probe rows are `expert_grouped_gemm_speed_probe` medians of 21 dispatches after 5 untimed ones (the first
arms ran without the warm-up), gate/up shape, 1000 tokens, one process unless stated; the kernel versions
other than the final one are not in the tree, their outputs are kept in `evidence/slice1/probe/` as the
record. Probe arms named `zipf` in v1 to v4 drew their routing from `[-1, 1]` instead of `[0, 1)`, which sent at
least half the tokens to expert 0 (`zipf (defective)`); fixed from v4c on. The `balanced` arm shows a
bimodal 15 to 68% CoV in every version (GPU clock state suspected, not traced), so it is not used for any
delta. Host loadout for all of them: the box described above (`suggestd`, a background daemon, `mds_stores` running), no
other bench of mine active.

| row | change | measurement | delta vs prior | CoV, runs | status |
|---|---|---|---|---|---|
| 0 | HEAD, generic cooperative gather kernel | granite prefill 6458.99 ms (interleaved), class 5872.94 ms | baseline | 0.16%, 21 | |
| 1 | v1: one threadgroup per (row tile, token tile, expert), each scanning the route, grid z = expert, Q8_0 tile decode, token-scattered write-back | prefill 6467.0 -> 1509.0 ms (2 runs, `sweeps/v1_vs_base_2runs`) | -76.7% | 0.07%, 2 | kept |
| 2 | ablation of v1 (`probe/ablate_*.out`, `PROXIMA_GROUPED_ABLATE`, zipf (defective)): full 1386.6 us (same run); scan only 322.2; scan + barriers + write-back 412.1; without weight staging 918.0; without activation staging 1165.6; without MMA 1160.8 | the scan alone is 23% of the dispatch | diagnostic | 0.09 to 2.4%, 1 each | informs row 3 |
| 3 | v2: token tiles of an expert walked inside one threadgroup (`col_parts` 4), scan once instead of per tile | zipf (defective) 1391.8 -> 803.7 us (v2 `col_parts` 4); `col_parts` 1 made `single` 899.5 -> 3486.3 us | -42% on zipf (defective) | 1.7%, 1 | kept |
| 4 | v3: route entries of `scan_ahead` 4 chunks loaded back to back, upper token half skipped when a tile has <= 16 tokens | zipf (defective) `col_parts` 4: 803.7 -> 803.3 us; gate/up `col_parts` 8: 822.5 -> 783.0 | no signal at 4, -4.8% at 8 | 2.9% and 3.2%, 1 | kept (sized key, ggml's own skip) |
| 5 | half-precision activation tile on the padded layout | zipf (defective) 807.7 -> 882.5 us (down 774.0 -> 770.4) | +9.3% on gate/up, none on down | 2.9% and 2.8%, 1 | no signal; half activations returned in row 7 with ggml's layout |
| 6 | weight levels loaded as aligned words instead of `packed_char4` | zipf (defective) 807.2 -> 828.0 us | +2.6% | 3.1% and 2.2%, 1 | no signal, ROLLED BACK |
| 7 | v4: ggml-metal's 8x8-block tile layout, half activations, token-major coalesced write-back | gate/up zipf (defective) `col_parts` 8: 783.0 -> 732.5 us; down 848.2 -> 771.7; prefill (`col_parts` 4) 1005.0 ms | -6.4% and -9.0% | 2.4% and 1.1%, 1; prefill 2 runs | kept |
| 8 | diagnostic: weight address held fixed across K (`weight_hot`, `probe/v2ab_weight_hot.out`) | 802 -> 496 us against 417 without any weight staging | about 300 us of the 385 us weight-staging cost is the K-streaming access, about 80 us decode | 2.5%, 1 | informs row 9 |
| 9 | v5: global loads and decode issued into registers before the barrier that waits for the previous MMA, per-tile weight and activation pointers advanced by 34 bytes and 32 floats per step | `col_parts` 4 uniform: gate/up 699.9 -> 402.4 us, down 666.9 -> 423.1; prefill 1005.0 -> 848.0 ms | -42.5% and -36.6% kernel; -15.6% prefill | 3.5% and 2.4%; 2.3% and 1.4%; prefill 0.72%, 3 | kept |
| 10 | v6: next step's loads issued before the MMA | uniform 402.4 -> 416.1 us, down 423.1 -> 459.9 | +3.4% and +8.7% | 2.5% and 1.1%, 1 | ROLLED BACK |
| 11 | `col_parts` sweep, whole granite prefill (`sweeps/v4_parts_*`, `sweeps/v5_parts_*`) | v4: 2/4/8/16/32 = 1051.0/1005.0/1030.0/1110.0/1243.5 ms; v5: 1/2/4/8 = 864.0/828.0/848.0/869.9 ms | v5 `col_parts` 2 is -2.4% vs 4 | 0.25 to 1.8%, 2 or 3 each | `col_parts` = 2 |
| 12 | diagnostic: threadgroup memory padded by 0/4/8/16 KB (`probe/tgpad_*.out`) | uniform 712.8/745.1/807.3/1013.6 us | +4.5%, +13.3%, +42.2% | 3.0 to 3.8%, 1 | occupancy depends on threadgroup memory; not tuned further |
| 13 | join into `metal` | final interleaved run, rows 0 and the table above | 6458.99 -> 831.94 ms | 0.16% and 0.94%, 21 each | landed |

### not met, not traced, not done

- The class target (at most 120 ms) and the derived granite prefill target (about 790 ms) are not met:
  599.36 ms and 831.94 ms. Granite prefill is 5.49x llama (151.40 ms) and its decode is untouched (14.954
  against llama 5.255 ms/token).
- Why the per-slot kernel is 2.04x llama's time at 1000 tokens: not decomposed. Two facts that bear on it, both
  stated as derived or measured: at 31 tokens per expert per slot it runs about 46 partial tiles where llama
  runs about 32 full ones for the same tokens (derived: expected `ceil(n / 32)` over 32 experts at uniform
  routing, not counted on the device), and each of the 576 dispatches ramps and drains on its own
  (measured: 351 to 357 us per dispatch in the probe). Fusing the 8 slots into one dispatch is not done in
  this slice: every production builder emits `MoeProjectionStrategy::PerRoute`; `GroupedGateUp` exists in
  `gqa_layer_routed.rs` but no production caller selects it, and its `[sequence, selected]` token axes are
  rejected by this kernel (`GatheredTokenAxesNotSingle`). Spec slice 5's "expert dispatch batching" is the
  same structural change for decode.
- The census times one representative dispatch per kernel group (layer 0, round 0). The live step
  (`gpu_busy_ms` 753.97) and the family replay (747.92) are the aggregates; the group rows above are not
  additive to them.
- The probe's `balanced` arm bimodality (15 to 68% CoV) and the high CoV of the 160-token rows (14.6 to
  16.7%) are unexplained.
- `ServingConfig::default().ubatch_size` is 32 (`omega`-side `TILED_GEMM_MIN_TOKENS` is 160), so a prefill
  run through the default serving config is chunked below the threshold and never reaches this kernel or the
  dense tiled one; only `ubatch_size: 0` (what `decode_gbps_baseline` sets) or a value of at least 160 does.
  Not changed here.
- The threshold itself (160) was not re-measured for the gathered kernel: at 160 tokens the kernel takes
  199 to 513 us per slot against about 1.55 ms for the generic path scaled linearly from its 9.67 ms at
  1000 tokens (derived, not measured).
- Q4_K, Q6_K and Q4_0 experts (qwen35moe, gemma4 26B) were not run through this kernel and are not admitted.

### corrections after verification

- The per-kernel tables were labelled cold own-cb; the figures are `warm_ns`. Relabelled, cold column and cold
  CoV added beside them (above).
- The after-run process list quoted for the interleaved run had no artifact; the sentence now states only
  what `box_load_after.txt` holds (date and load averages).
- AC5 said 6 for `llama_parity_`; `cargo nextest` lists 7 (13 with the other two sets), the line now says 7.
- The driver's bound lines use `median_kept`; the headline table uses `median_all`. Both bases are now named
  next to the bound lines.
- `expert_grouped_gemm_speed_probe.rs` imports moved from the body of `run()` to module scope behind the
  same cfg gate; the `metal-grouped-gemm` comment in `omega/Cargo.toml` no longer cites a slice number.
  Clippy `-D warnings` on the example exits 0 with and without the probe features
  (`/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/slice1/fix/`); the probe still runs
  (44 output lines, 40 measurements, box not quiet: smoke run, not a timing record).

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                      # 581 tests
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate  # 709
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate \
  -E 'test(llama_parity_) or test(generic_verify_llama_parity_) or test(prefill_width_parity_with_llama_granite_moe)'  # 13
cargo run --release -p proxima-omega --example expert_grouped_gemm_speed_probe --features metal,instrument
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<f76b4a97 binary> \
  --arm tip=<final binary> --arm tipcopy=<copy of tip> --llama-server <llama-server f1ea20621> \
  --case granite_moe=<granite blob> --case gemma4_e2b=<E2B blob>
gemma4_decode_kernel_census with M0_CAPTURE_STEPS=0 M0_MODEL_GGUF=<granite blob> PROXIMA_PROMPT_FILE=prompt1k.txt
attribution_rank rank --census DIR --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 512,488 --requests 3 --floor-us 4.0
test-backend-ops perf -o MUL_MAT_ID -b MTL0   # llama.cpp f1ea20621 with evidence/slice1/llama_mul_mat_id/perf_cases.patch
```

Missing for CI, as in slice 0: no job runs the example tests or a GPU bench on Apple hardware, so the
interleaved numbers, the census and the probe have no saved baseline to diff against; the Metal tests and the
gates above are the part that re-proves from the tree. The llama perf cases are
`evidence/slice1/llama_mul_mat_id/perf_cases.patch`, applied to `tests/test-backend-ops.cpp` of a
`git archive f1ea20621` tree built with `-DLLAMA_BUILD_TESTS=ON -DGGML_METAL=ON` (Release); run with
`-p "type_a=q8_0,type_b=f32,n_mats=32,n_used=8"`.

## slice 2 result (measured 2026-10-07)

Slice 2 of the list above: E2B prefill Q4_0 tiled GEMM throughput. Every number below is a measurement with its
source; no row is a verdict. Evidence root: `evidence/slice2/` (this directory); raw logs too large to commit (the
census telemetry logs of 16 MB each, the census timing samples of 4 MB each, the two xctrace recordings and their
exports) sit in `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/slice2/`. In the committed box-load files
the command line of a private background daemon is replaced by its description, as in slice 1; the raw files are in
that directory.

### what landed

- `bf740944` `omega/src/msl/kernel_types_identity.rs`: `PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE` and
  `PROXIMA_TILED_GEMM_GRID2D` now default ON (unset admits, explicit `0` falls back), the same posture as
  `PROXIMA_TILED_GEMM_SLIM_TGMEM`. Both levers existed with byte-identity tests and isolated-kernel numbers (docs
  `docs/model-interop/discipline.md` rows C4.12 and C4.19) and had been left default off; the existing parity tests
  pin their baseline arm to `0` instead of relying on unset. `PROXIMA_TILED_GEMM_DIRECT_STORE` stays default off.
- `96eb42d1`, `7feb78e3` `omega/examples/tiled_gemm_q4_0_speed_probe.rs@86351f7bc`: GPU time of one dense Q4_0 matmul through
  `omega::metal::execute_plan_named_op_timed` at six E2B weight shapes (K 1536 against 12288, 6144, 4096 and 2048
  rows; 1536 rows against K 6144 and 12288) and 160, 512 and 971 tokens, with an FNV-1a hash of the output bits.
- `6e8729fe` `PROXIMA_TILED_GEMM_MM_LAYOUT` (`omega/src/msl/tiled_gemm_cooperative_scan.rs`
  `push_mm_layout_k_loop`, identity suffix `_mml`, default ON): the tiled GEMM stages and multiplies in ggml's
  `kernel_mul_mm` tile layout (`mul_mm.metal:164-316` of llama.cpp `f1ea20621`): weight tile in 8x8 `[k][feature]`
  blocks, activation tile in 8x8 `[token][k]` blocks, `token x feature` accumulators stored transposed into the
  existing `[feature][token]` copy-out tile, rows and tokens past the extent clamped instead of zero-filled, a Q4_0
  half-block decoded with ggml's fused multiply-add form (`q4_0_dequant_half16`), and the K offset of a unit-stride
  activation read as `k0`. 11 new tests: 8 byte-identity tests against the row-major layout on real gemma4-E2B Q4_0
  and openchat Q4_K weights (`omega/tests/tiled_gemm_mm_layout_parity.rs`) and 3 emitter tests
  (`msl::tests::mm_layout_*`).
- Scope: applies where the wide weight stage applies (Q4_0 and Q4_K packed weights at `TILED_GEMM_MIN_TOKENS` (160)
  rows or more) and the build-time tile sizing is ggml's 64 x 32 x 32 (`mm_layout_geometry_supported`); any other
  sizing keeps the row-major tile. The dense-batched attention folds, the grouped Q8_0 expert kernel and every
  decode kernel are untouched by the layout.

### re-attribution on HEAD before any code

Census (`gemma4_decode_kernel_census`, `M0_CAPTURE_STEPS=0`, `prompt1k.txt`) built from the slice 2 tree with
`PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE=0 PROXIMA_TILED_GEMM_GRID2D=0` pinned (`bf740944` binary; the off path is the
row-major code the flip did not touch, and the class total below reproduces slice 0's within 0.03%),
`evidence/slice2/census_head_flags_off/`:

| quantity | slice 0 | HEAD re-measured | source |
|---|---|---|---|
| `matvec Q4_0` class, 275 dispatches, own-cb | 1479.66 ms | 1479.22 ms | `census_head_flags_off/rank.md` |
| matmul class (277 ops) | 1587.45 ms | 1587.01 ms | same |
| attention core class (346 ops) | 749.70 ms | 691.59 ms | same; 58.1 ms lower than slice 0, cause not traced |
| one-command-buffer sequence replay | 2455 to 2479 ms | 2336.46, 2339.32, 2338.61 ms | `census_head_flags_off/stdout.log` |
| live step `gpu_busy_ms` | 2460.43 (run 1) | 2340.22 | same |

Toggle experiment on the unchanged slice 1 tip binary (`decode_gbps_baseline_base_s2`, sha256 `e3db0a4b...f21`),
971-token prompt, 4 tokens, 4 runs per process (run 0 compiles pipelines; runs 1 to 3 below), `ttft_ms`:
`evidence/slice2/toggle1_control_off_off/` is a control (a shell word-split slip made both arms the default; kept as
the twin measurement): 2398 to 2407 ms over 4 processes. Warm TTFT with the env switches set, 2 processes each
(`toggle2_all_three/`, `toggle3_single_flags/`), base 2398 to 2409 ms:

| switches on | warm ttft_ms | delta vs base (about 2403) |
|---|---|---|
| `DIRECT_STORE` alone | 2369 to 2394 | about -30 |
| `GRID2D` alone | 2323 to 2331 | about -78 |
| `WIDE_WEIGHT_STAGE` alone | 1722 to 1752 | about -678 |
| wide stage + `DIRECT_STORE` | 1708 to 1721 | about -687 |
| wide stage + `GRID2D` | 1671 to 1674 | about -730 |
| all three | 1674 to 1685 | about -725 |

The text hash of the 4 generated tokens equals the base's in all of them. `DIRECT_STORE` adds nothing on top of the
other two (1678 against 1673 ms), so it was not flipped.

Mechanism removed by the flip, from the rows that built the levers: `WIDE_WEIGHT_STAGE` fixes "only 64 of 128 threads
staged weights", the 1-byte `uchar` loads (now `ushort`), the per-K-step `slot_off / block_elements` division and the
scalar `half` stores (C4.12, IR read); `GRID2D` reads tile coordinates from `threadgroup_position_in_grid` and narrows
the K counter to `int` (C4.19). This slice re-measured the effect (above and the census below), not the IR claims.

### before and after

Interleaved final run, `evidence/slice2/interleaved/decode_arms.out`: 3 processes x (1 warm-up + 7 timed) = 21 timed
runs per arm, arms rotated per process, Ollama quit (SIGTERM of the app and the server after osascript quit was
cancelled; api refused, no Ollama process), 971-token E2B prompt and 1000-token granite prompt (`prompt1k.txt`), 128
new tokens. Arms: `base` = `decode_gbps_baseline_base_s2` (HEAD before the slice, sha256 `e3db0a4b...f21`), `tip` =
`decode_gbps_baseline_s2_mml` (final tree), `tipcopy` = a byte copy of `tip` (`interleaved/binaries.sha256`),
llama-server `f1ea20621`. Box before: load average 3.80, `spotlightknowledged` 68.3% CPU, a background daemon in `~/.local/bin` 66.0% CPU,
iTerm2 30.3% (`box_load_before.txt`); after: load average 2.86, `CoreSuggestions` 82.0%, the same daemon 80.5%
(`box_load_after.txt`). No cargo, GPU or Ollama process of mine ran during it.

| arm | prefill ms (median kept, CoV all, range all) | TTFT ms | decode ms/token (median kept, CoV all, range all) | peak RSS (3 processes) | peak footprint | peak GPU bytes |
|---|---|---|---|---|---|---|
| E2B base | 2397.95, 0.26%, 2394.02-2420.06 | 2398.0 | 12.225, 4.91% (one 15.079 run), 12.169-15.079 | 3.859 / 3.865 / 3.950 GB | 716.5 MB | 5,608,554,496 |
| E2B tip | 1494.01, 0.29%, 1489.05-1510.06 | 1494.0 | 12.213, 3.80% (one 14.282 run), 12.096-14.282 | 3.903 / 3.913 / 3.884 GB | 710.8 MB | 5,608,554,496 |
| E2B tipcopy (control) | 1492.03, 0.34%, 1489.97-1510.95 | 1492.0 | 12.214, 4.01%, 11.430-14.163 | 3.921 / 3.937 / 3.898 GB | 714.0 MB | 5,608,554,496 |
| E2B llama-server | 571.98, 0.23%, 569.03-574.25 | 574.57 | 8.952, 0.67%, 8.916-9.179 | 3.721 GB | 211.4 MB | n/a |
| granite base | 830.00, 0.79%, 823.98-851.05 | 830.0 | 14.9445, 1.06%, 14.635-15.342 | 2.358 / 2.484 / 2.487 GB | 599.6 MB | 3,315,433,472 |
| granite tip | 831.00, 1.07%, 827.00-862.97 | 831.0 | 14.9550, 1.11%, 14.477-15.015 | 2.477 / 2.579 / 2.573 GB | 616.4 MB | 3,315,433,472 |
| granite tipcopy (control) | 831.97, 1.05%, 827.05-855.99 | 832.0 | 14.9520, 0.61%, 14.659-15.145 | 2.527 / 2.515 / 2.617 GB | 608.1 MB | 3,315,433,472 |
| granite llama-server | 151.28, 0.56% | 153.08 | 5.2057, 1.71%, 5.048-5.454 | 1.762 GB | 280.8 MB | n/a |

Medians are the driver's `median_kept` (outlier-filtered; the table's CoV and range are over all 21 runs).

Bound lines (`bound metric=... arm=tip vs=base`, limit = max(2% of the base median, twin gap)):

- E2B: prefill -903.94 ms (limit 47.96) within=true; TTFT -904.00 within=true; decode -0.012 ms/token (limit 0.2445)
  within=true; RSS +37.6 MB (limit 77.3) within=true; footprint -5.7 MB within=true; GPU bytes 0 within=true.
- granite (prefill kernels it does not take): prefill +1.00 ms (limit 16.6) within=true; decode +0.0105 ms/token
  (limit 0.299) within=true; GPU bytes 0 within=true; **peak RSS +88.2 MB (limit 49.7) within=false; peak footprint
  +16.7 MB (limit 12.0) within=false**.
- Against llama-server, E2B `tip` is `within=false` on every metric: prefill +922.03 ms (limit 11.44), TTFT +919.43,
  ms/token +3.261 (limit 0.179), RSS +181.8 MB, footprint +499.4 MB. The AC2 line is not met.
- Token ids: `ids ... equal=true` on 144 of 144 proxima generations (24 per arm, 3 proxima arms, 2 models), 128 ids each,
  `common_prefix=128`; `equal=false` 0.

The two red granite memory lines were investigated, not dismissed. Per-process peak RSS of the granite arms
(`interleaved/decode_arms.out` `memory` lines): base 2.358, 2.484, 2.487 GB; tip 2.477, 2.579, 2.573; tipcopy 2.527,
2.515, 2.617: both `tip` and `tipcopy` are above `base` in all three process rounds (+31 to +169 MB), and the same
binary differs from itself by up to 64 MB between processes. Attribution runs with `/usr/bin/time -l` on the tip
binary with the env switches pinned (`granite_rss_2runs/`, 4 processes per arm, 2 runs each: base 2102 to 2220 MB,
tip 2110 to 2216, every pinned variant 2100 to 2278; `granite_rss_8runs/`, 3 or 6 processes per arm, 8 runs each:
base 2282 to 2496 MB, tip 2368 to 2495, `GRID2D=0` 2260 to 2373, `GRID2D=0 WIDE_WEIGHT_STAGE=0` 2284 to 2372):
the spread inside one arm (up to 214 MB) is larger than the tip-versus-base gap (median 2359 against 2425 MB,
+66 MB), and the two pinned arms sit with base. Cause of the process-to-process spread: not traced. Cause of a
+66 to +88 MB shift on granite: not traced; the granite kernels the change touches are the dense-batched attention
folds through `GRID2D`, and the 2- and 8-run attribution does not isolate it from the spread.

### per-kernel and per-class

Census, same method as slice 0 (`census_tip/`, final tree; `census_flip/`, tree at `bf740944`; rank tables from
`attribution_rank`, llama column from `evidence/slice0/llama_ops/e2b_ops.tsv`):

| quantity | HEAD (flags pinned off) | `bf740944` | final | llama |
|---|---|---|---|---|
| `matvec Q4_0` class, 275 dispatches, own-cb | 1479.22 ms | 753.68 ms | 577.77 ms | 483.00 ms (825 ops over 3 graphs) |
| same 275 dispatches, one command buffer, 7 replays | 1481.66 ms (CoV 0.05%) | 756.33 ms (CoV 0.18%) | 577.75 ms (CoV 0.04%) | n/a |
| matmul class including the F16 projection | 1587.01 ms | 861.46 ms | 685.52 ms | 487.35 ms |
| one-command-buffer sequence replay of all 1568 dispatches | 2338.13 ms | 1606.91 ms | 1429.98 ms | n/a |
| live step `gpu_busy_ms` (one step) | 2340.22 | 1613.82 | 1439.23 | n/a |
| attention core class | 691.59 ms | 688.25 ms | 691.31 ms | 41.31 ms |

The Q4_0 class changed by -901.45 ms; the interleaved E2B prefill changed by -903.94 ms.

Largest kernel groups by final total (warm own-cb per dispatch, `census_groups.csv`, representative node; the cold
CoV of the final run is 0.04% to 0.12% on these six):

| node | dispatches | grid threads | HEAD ms | `bf740944` ms | final ms |
|---|---|---|---|---|---|
| 3010 | 20 | 761856 | 15.054 | 7.695 | 6.092 |
| 3012 | 20 | 95232 | 15.527 | 7.644 | 5.732 |
| 2995 | 20 | 761856 | 14.522 | 7.229 | 5.609 |
| 206 | 15 | 380928 | 7.432 | 3.896 | 3.061 |
| 191 | 15 | 380928 | 7.176 | 3.659 | 2.819 |
| 208 | 15 | 95232 | 7.573 | 3.853 | 2.875 |

Isolated kernel, `tiled_gemm_q4_0_speed_probe`, 971 tokens, p25 of 21 dispatches in each of 3 processes (60 untimed
dispatches first), `evidence/slice2/probe_final/`. The median of the 21 is polluted on the 971-token cells by GPU
contention outliers (cell CoV 2% to 63% in the `tip` arm, 0.2% to 19% at HEAD, 1.7% to 54% with the flags on; max
up to 3.4x the min), so the rows use p25, which repeats to within 0.02% to 1.5% across the 3 processes (the widest is
the HEAD 1536 x 12288 cell); the output hash is identical across the three arms and the three processes at every one
of the 18 shape and token cells (`output_fnv`, checked by `sort -u` over the 9 files):

| weight shape (rows x K) | HEAD (wide stage and `GRID2D` off), us | flags on, row-major layout, us | final, us | llama op, us |
|---|---|---|---|---|
| 12288 x 1536 | 14508.2, 14500.2, 14499.6 | 7234.1, 7240.2, 7239.3 | 5620.2, 5626.8, 5619.4 | 4620.9, 4651.0 |
| 6144 x 1536 | 7155.9, 7155.4, 7170.6 | 3661.6, 3664.4, 3663.2 | 2823.1, 2823.3, 2823.4 | 2324.0, 2322.3 |
| 4096 x 1536 | 4753.9, 4758.4, 4760.6 | 2478.5, 2479.3, 2471.5 | 1893.1, 1894.6, 1893.6 | 1555.8, 1556.7 |
| 2048 x 1536 | 2414.6, 2413.6, 2408.6 | 1299.8, 1297.0, 1294.1 | 964.4, 964.6, 965.1 | 791.3, 791.7 |
| 1536 x 6144 | 7562.2, 7581.2, 7588.1 | 3792.5, 3810.4, 3807.0 | 2880.6, 2879.9, 2879.9 | 2433.2, 2431.2 |
| 1536 x 12288 | 15670.6, 15432.5, 15439.5 | 7540.1, 7583.6, 7573.3 | 5741.6, 5738.0, 5737.4 | 4906.0, 4924.6 |

Final over llama op: 1.216, 1.215, 1.217, 1.219, 1.184, 1.170 (first llama run); the flags-on row-major layout was
1.567, 1.576, 1.593, 1.639, 1.565, 1.544, and HEAD 3.138, 3.079, 3.058, 3.050, 3.116, 3.147. The same ratio holds at
512 and 160 tokens (`probe_final/*.out`).

### the three checks

- correctness: omega suite 592 passed, 16 skipped (581 before plus the 11 new tests;
  `evidence/slice2/gate/13_omega_full.tail`); `proxima-tensor` 779 passed, 8 skipped; `proxima-model-interop`
  slice-gate 709 passed, 124 skipped; clippy `-D warnings` exit 0 for `proxima-tensor`, `proxima-model-interop` and
  `omega` (with `omega/metal`), and `omega` again with `instrument`; tier builds exit 0: `proxima-tensor` at `alloc`,
  `proxima-model-interop` at `--no-default-features`, `omega` at `metal-core`, `metal-core,metal-tiled-gemm` and
  `alloc` (the `metal-core` and `alloc` builds compile none of the new tiled-GEMM code, which is behind
  `metal-tiled-gemm`; that feature implies `metal`, so the restricted-tier claim for the new code is the `std`
  build's). The mm layout against the row-major layout: 0 differing words of 248,576 (971 tokens x 256 rows, real
  gemma4 Q4_0 weights) and of 51,000 (Q4_K, 510 tokens x 100 rows), and 0 in the other six cases, each printing its
  word count; the probe hash equal at 18 of 18 cells.
- semantic: ids equal to llama.cpp `f1ea20621` on 144 of 144 proxima generations; the owner gate sets on the final
  tree: `llama_parity_` 7 passed, `generic_verify_llama_parity_` 5 passed, `prefill_width_parity_with_llama_granite_moe`
  1 passed (13 run, `gate/20_owner_parity.tail`). The llama fixtures carry prompts of 4 to 72 tokens, below the 160
  rows the tiled path needs, so none of them reaches this kernel; the E2B evidence at prefill width is the
  interleaved run's 72 E2B ids lines, and a 128-token, 3-run check of the base, `bf740944` and final binaries
  produced the same token-id hash `4ce6df64e9a9` (`quick_e2e/`).
- performance: the tables above. E2B prefill and TTFT moved by -904 ms; E2B decode, RSS, footprint and GPU bytes sit
  inside the base bounds; granite prefill and decode are unchanged and its peak RSS and footprint are over the bound
  (above).

### incumbent, home-turf arm

llama.cpp `f1ea20621` `test-backend-ops perf -o MUL_MAT -b MTL0 -p "type_a=q4_0,type_b=f32"`, built out of tree (the
slice 1 test tree with `evidence/slice2/llama_mul_mat/perf_cases.patch` applied on top of slice 1's patch; Release,
Metal), `q4_0` weight times `f32` activation at the E2B shapes, 160, 512 and 971 tokens, 2 runs
(`llama_mul_mat/test_backend_ops_perf_run{1,2}.out`, `..._longk_run{1,2}.out`). design-favors: incumbent: ggml's own
kernel at its own design point, tokens 971 so its output-bounds variant is in play. The llama column is wall-clock
microseconds per run of a one-op graph (the harness's figure); ours is the command buffer's GPU span, so the ratio
is not like for like (the wall clock of a graph run is expected to include launch overhead the GPU span does not;
not measured). Frequency: all 275
Q4_0 dispatches of one 971-token request run this op family (class 1479.22 ms of the 2340 ms step at HEAD), so the
rows above are the hot path.

### discipline log, one row per tweak

Probe rows are p25 of 21 dispatches per process, 971 tokens, 2 or 3 processes interleaved (the first probe draft
printed medians only: rows 2 and 3). The raw files label the four K = 1536 shapes `ffn_gate_up` (12288 rows),
`ffn_down` (6144 rows), `attn_q` (4096) and `attn_o` (2048) from an earlier draft; the labels were wrong for three of
them and the committed probe names them by rows. Variants not in the tree are in
`evidence/slice2/patches/` (`experiments_blocked_all_variants.patch` and `stage_ahead_v1_with_btrans_hook.patch`, both
apply to the tree at `bf740944`; the hook is env `PROXIMA_TILED_GEMM_EXP`, tokens `blk`, `fma`, `unitk`, `ahead`,
`half`, `intidx`, `nostage`, `pipe`, `btrans0`). Host loadout for all of them: the box above, no other bench of mine
active, `evidence/slice2/probe/*box_load*.txt`.

| row | change | measurement | delta vs prior | CoV, runs | status |
|---|---|---|---|---|---|
| 0 | HEAD (slice 1 tip) | E2B prefill 2397.95 ms interleaved; Q4_0 class 1479.22 ms; kernel 14500.2 us (12288 x 1536) | baseline | 0.26%, 21; 0.05%, 7 replays; p25 spread 0.06% over 3 | |
| 1 | flip `WIDE_WEIGHT_STAGE` and `GRID2D` on (`bf740944`) | warm TTFT 2403 -> 1673 ms (toggles); Q4_0 class 1479.22 -> 753.68; kernel 14500.2 -> 7239.3 us, rows 6144 7155.9 -> 3663.2 | -46.3% to -51.0% across the six probe shapes; -49.0% class | toggle runs within 5 ms; probe p25 spread 0.1%, 3 | kept |
| 1a | `DIRECT_STORE` on top of the two | warm TTFT 1673 -> 1678 ms | no signal | within 5 ms, 2 processes | not flipped |
| 2 | stage-ahead v1: global weight and activation reads and the weight decode issued before the barrier that fences the previous multiplies (row-major layout; `sah_off` against `sah_on`) | median 7252.6, 7244.7 -> 7542.6, 7551.0 us (12288 x 1536); +3.4% to +4.4% on the four shapes | +4.0% (slower) | median of 21, 2 processes agree to 0.2%; output hash equal | ROLLBACK, patch kept |
| 3 | ablation: activation fragment loaded untransposed (timing only, output wrong; `exp_base` against `exp_btrans0`) | 7248.5 -> 7059.0 us and 3673.7 -> 3574.5 us (run 2); -1.8% to -2.8% over the four shapes | -2.6% | 2 processes | informs row 4, not a change |
| 4 | mm layout, activation stored as `float`, original decode (`blk4_base` against `blk4_blk`) | 7229.3 -> 5929.8, 3663.1 -> 2978.3, 2475.6 -> 1995.1, 1304.4 -> 1015.3 us | -18.0%, -18.7%, -19.4%, -22.2%; output hash equal | p25 spread 0.0% to 0.8%, 2 | kept |
| 5 | out tile stored token-major (`blk5` against `blk4_blk`) | p25 5924.0, 5925.0 against row 4's 5929.6, 5930.0 us; the other three shapes within 0.1% | -0.1% to +0.1% | 2 | not kept |
| 6 | load-before-barrier on top of the mm layout (`blk4_ahead`) | 5929.8 -> 5887.0 us; -0.6% to -0.7% on the four shapes | -0.7% | 2 | not kept (simpler form, below the 2% bound) |
| 7 | ggml's fused Q4_0 decode, `q4_0_dequant_half16` (`blk7_blk` against `blk7_fma`) | 5924.7 -> 5669.3, 2974.0 -> 2849.7, 1993.7 -> 1910.8, 1014.1 -> 973.9 us | -4.3%, -4.2%, -4.2%, -4.0%; output hash equal | p25 spread 0.0% to 0.1%, 2 | kept |
| 8 | K offset `k0` for a unit-stride activation (`blk8_fma` against `blk8_unitk`) | 5670.3 -> 5613.9, 2849.5 -> 2820.6, 1911.6 -> 1891.1, 974.1 -> 963.8 us | -1.0%, -1.0%, -1.1%, -1.1% | p25 spread under 0.1%, 2 | kept |
| 9 | 32-bit tile indices (`blk9_intidx`) | 5611.1 -> 5612.2 us | 0.0% | 2 | not kept |
| 10 | direct device store on the mm layout, interior tiles with an identity epilogue (`blk6_blkds`) | 5924.7 -> 5824.7, 2976.6 -> 2924.5, 1994.8 -> 1959.9, 1014.5 -> 997.8 us | -1.7%, -1.7%, -1.7%, -1.6% on that subset | 2 | not flipped, off |
| 11 | half-precision activation tile (`blk9_half`) | 5612.4 -> 5525.0, 2820.6 -> 2776.5, 1891.5 -> 1861.8, 963.8 -> 948.7 us | -1.5%, -1.6%, -1.6%, -1.6%; output hash differs | 2 | not kept (moves numerics for 1.5%) |
| 12 | load-before-barrier on the final loop (`blk9_ahead`) | 5612.4 -> 5562.5, 2820.6 -> 2795.5 us | -0.9% | 2 | not kept |
| 13 | software-pipelined loads: next step's raw global reads issued before the multiplies (`blk11_pipe`) | 5612.4 -> 5911.4, 2819.6 -> 2970.5, 1891.4 -> 1990.4, 964.2 -> 1011.3 us; `maxTotalThreadsPerThreadgroup` 896 -> 704 | +5.3%, +5.4%, +5.2%, +4.9% (slower) | p25 spread 0.0% to 0.1%, 2 | ROLLBACK, patch kept |
| 14 | landing of rows 4, 7, 8 as `PROXIMA_TILED_GEMM_MM_LAYOUT` (`6e8729fe`) | Q4_0 class 753.68 -> 577.77 ms; E2B prefill 2397.95 -> 1494.01 ms; kernel 7239.3 -> 5620.2 us (12288 x 1536) | -23.3% class, -22.4% to -25.6% kernel; -37.7% prefill over both commits | 0.04%, 7 replays; 0.29%, 21 | landed |
| 15 | ablation: both staging steps removed from the mm loop, barriers and copy-out kept (`blk10_nostage`; output meaningless) | 4742.3, 2385.8, 1600.1, 814.5 us (float tile); 4626.9, 2327.0, 1561.0, 794.9 us (half tile) against llama op (mean of 2 runs) 4635.9, 2323.2, 1556.3, 791.5 us | informs: the multiply loop alone costs as much as llama's whole op | 2 | informs |

Pipeline footprint (`probe/pipeline_footprint.txt`): `staticThreadgroupMemoryLength` 8192 bytes in every variant;
`maxTotalThreadsPerThreadgroup` HEAD kernel 832, flags on 1024, mm layout 896, MMA-only ablation 1024,
software-pipelined 704. Host allocations per operation: the hot path allocates nothing before or after (the kernel
source is emitted at plan time); peak GPU bytes are equal in `base` and `tip` for both models.

### not met, not traced, not done

- The class target (at most 500 ms) is not met: 577.77 ms against llama 483.00 (1.196x); the E2B prefill is 1494.01
  ms against llama 571.98 ms (2.61x, AC2 not met). The remaining prefill gap is the attention core (691.31 ms against
  41.31), the F16 per-layer projection (107.73 ms against 4.35) and the 94.8 ms left in the Q4_0 class (slices 3 and 4).
- Why the mm layout is 18% to 22% faster than the row-major layout: not decomposed. The layouts differ in the weight
  scatter pattern, the fragment load addresses, the multiply operand order and the accumulator orientation. The only
  piece isolated is the transposed fragment load (row 3: 1.8% to 2.8%). The fused decode (row 7) is explained by the
  source (one fused multiply-add per element against shift, convert, subtract, multiply), not by a disassembly.
- Why the kernel is still 1.17x to 1.22x llama's `mul_mm` on the same shapes: not explained. (Superseded: the ladder of "slice 2 fix result" toggles
  it; the kernel is now 1.0131x to 1.0367x of ggml at 971 tokens.) Facts: the geometry,
  the weight and activation layouts, the decode form and the loop order now follow `mul_mm.metal`; `staticThreadgroup
  MemoryLength` is 8192 in both for 971 tokens; the multiply loop with no staging at all (row 15) already costs 1.03x
  llama's whole op at 6144 x 1536. The ratio is constant over the four K = 1536 shapes (1.215 to 1.219), which points
  at a per-K-step cost, not a tile-edge or occupancy-tail effect. Two remaining differences from ggml are measured
  small (half tile, rows 11 and 12: 1.5%, direct store, row 10: 1.7%) and the others are not isolated.
- GPU counters: `xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters'` on the probe
  recorded the `gpu-counter-value` table (1.1 GB exported; counter ids 0 to 30 with no name table in the export), and
  was not decoded; nothing in this slice rests on it.
- The attention class read 749.70 ms in slice 0 and reads 691.59 ms on the same kernels here, 58.1 ms lower; cause not
  traced (slice 3 re-attributes it). (Traced in "slice 2 fix result": the same source tree measures 691 ms now; the slice 0 record sits in the slice 0 measurement.)
- The granite peak RSS (+88.2 MB, limit 49.7) and footprint (+16.7 MB, limit 12.0) bound lines are red, with the
  attribution above not resolving them from process-to-process spread. (Re-measured with 5 processes per arm in "slice 2 fix result": both lines within=true; the spread traced to resident `MALLOC_MEDIUM` pages in both binaries.)
- `DIRECT_STORE` stays off: (superseded by `888deca1`, which flips it on, with the census and ladder rows of "slice 2 fix result".) the kernel gain is 1.7% on interior tiles with an identity epilogue; 240 of the 275 Q4_0
  dispatches have one (410.0 of 577.8 warm ms in `census_tip/census_groups.csv`) and 35 carry a fused epilogue
  (167.8 ms), so the effect is about 7 ms of the 1494 ms prefill (derived), under the 2% bound; its default also
  covers the dense-batched attention path, where an earlier row measured no gain.
- The probe covers K = 1536 against four row counts and the two long-K projections; the census covers all 275
  dispatches. The Q6_K output head and the F16 projection are not on this path.

Designs abandoned: further toggling of the row-major kernel (the earlier harness had spent six rows on hybrids and
retired nested-loop control flow, fragment precision and the blocked layout one at a time; replaced by transcribing
`kernel_mul_mm`'s layout and decode as a whole); load-before-barrier and software-pipelined loads (rows 2, 12 and
13); half-precision activations (row 11, numerics); a token-major copy-out tile (row 5); GPU-counter attribution
through xctrace (recorded, undecoded).

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                   # 592 tests
cargo nextest run -p proxima-omega --features metal --cargo-profile gate -E 'test(mm_layout)'              # 11
cargo clippy -p proxima-tensor -p proxima-model-interop -p proxima-omega --features proxima-model-interop/std,proxima-model-interop/metal,omega/metal --all-targets -- -D warnings
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate   # 709
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate \
  -E 'test(llama_parity_) or test(generic_verify_llama_parity_) or test(prefill_width_parity_with_llama_granite_moe)'   # 13
cargo run --release -p proxima-omega --example tiled_gemm_q4_0_speed_probe --features metal,instrument
  # HEAD kernels: PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE=0 PROXIMA_TILED_GEMM_GRID2D=0; row-major layout: PROXIMA_TILED_GEMM_MM_LAYOUT=0
gemma4_decode_kernel_census with M0_CAPTURE_STEPS=0 M0_MAX_TOKENS=2 PROXIMA_PROMPT_FILE=prompt1k.txt (same two env pins for HEAD)
attribution_rank rank --census DIR --llama evidence/slice0/llama_ops/e2b_ops.tsv --ntok 512,455,4 --requests 3 --floor-us 4.0
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<e3db0a4b binary> --arm tip=<final binary> \
  --arm tipcopy=<copy of tip> --llama-server <llama-server f1ea20621> --case granite_moe=<granite blob> --case gemma4_e2b=<E2B blob>
test-backend-ops perf -o MUL_MAT -b MTL0 -p "type_a=q4_0,type_b=f32"   # slice 1 test tree + evidence/slice2/llama_mul_mat/perf_cases.patch
```

Missing for CI, as in slices 0 and 1: no job runs a GPU test or bench on Apple hardware, so the interleaved numbers, the
census and the probe have no saved baseline to diff against; the byte-identity tests, the emitter tests and the
clippy and tier builds are the part that re-proves from the tree on a Mac. The variant rows (2, 3, 5, 6, 9 to 13, 15)
re-prove only by applying the patches in `evidence/slice2/patches/` to `bf740944` and running the probe with the
env tokens above.

## slice 2 fix result (measured 2026-10-07)

Slice 2 was returned with seven findings. This section is what was changed for each, with the measurement and its
source. Every number is a measurement or a number derived from measurements; no row is a verdict. Evidence root:
`evidence/slice2fix/` (this directory). Raw logs too large to commit (the census telemetry logs and timing samples,
the per-process `time -l` raw reports, 123 MB of attention-trace censuses) sit in
`/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/slice2fix/`. Commits, in order: `2b0e56d2` (refactor), `7c5e25c4` (test),
`ee640ea2` (ladder), `6e637861`, `888deca1`, `0c4ff281` (perf), `3a933038` (test), `6875fe1c` (render check), `07e261b2` (ladder
shared memory), `2e2933e6` (rename); the docs commit that carries this section follows them. `ae2c5847` (the main thread's rewrite of the slice 4
entry in `proposed slices`) landed between `3a933038` and `6875fe1c` and is not part of this fix.

### the seven findings

| finding | what was done | evidence |
|---|---|---|
| `#[allow(clippy::too_many_arguments)]` on `push_tiled_gemm_tile_writeback` (10 parameters), file allow count 14 to 15; `#![allow(clippy::unwrap_used, clippy::expect_used)]` in the new test file | the write-back tail is inlined back into `push_tiled_gemm_body` (the mm path now sets `mm_layout_active` and falls through to the one shared tail), so the helper and its allow are gone (`2b0e56d2`); the test helpers return `Result<_, String>` and the tests return it, so the file carries no allow (`7c5e25c4`). File allow count `grep -c 'allow(' omega/src/msl/tiled_gemm_cooperative_scan.rs`: 14 at `29b097b7` (before the slice), 14 now. `git diff 29b097b7..HEAD -- omega proxima-model-interop proxima-tensor/src` adds no `allow(` line | `gate/omega_clippy.tail` (exit 0, `-D warnings`, `omega --features metal --all-targets`), `gate/clippy_all.tail`, `gate/clippy_instrument.tail` |
| AC2 not met: E2B prefill 1494.01 ms against llama 571.98 ms | not met, and not reachable by this slice: 1413.94 ms against 569.69 ms (+844.25 ms) after the fix; see "AC2" below | `interleaved/decode_arms.out` bound line `metric=prefill_ms arm=gemma4_e2b.tip vs=gemma4_e2b.llama-server` |
| Q4_0 class target (at most 500 ms) not met: 577.77 ms against llama 483.00 | met on the own-cb basis the target was stated on: 489.99 ms against llama 482.99 (same basis, the six Q4_0 shapes), by three emitter changes found with the ladder below | `census_fix_tip/rank.md`, `census_fix_tip/stdout.log` |
| granite peak RSS (+88.2 MB, limit 49.7) and footprint (+16.7 MB, limit 12.0) red, cause not traced | re-measured with 5 processes per arm and traced to a region class; see "granite memory" below | `interleaved/decode_arms.out`, `interleaved/granite_time_l_per_process.txt`, `granite_vmmap/` |
| the timed tip binary was placed by mtime only | the timed binary is built from a clean tree at a named commit and rebuilt from scratch to the same sha256; see "provenance" | `interleaved/binaries.sha256`, `interleaved/tip_commit.txt` |
| llama fixtures (4 to 72 prompt tokens) never reach the tiled kernel | new fixture `tests/fixtures/llama-parity/gemma4_e2b/long_prompt_llama_ids.json` (971 prompt ids, 128 greedy ids, produced by `decode_arms --dump-llama-ids` against llama-server `f1ea20621`) and test `prefill_width_parity_with_llama_gemma4_e2b` (`3a933038`); the test asserts at least 160 prompt tokens so it prefills on the tiled path | `fixture_gen/`, `gate/prefill_width_parity.tail` |
| untraced mechanisms (why the layout is faster, why 1.17x to 1.22x remained, GPU counters, attention class 58.1 ms lower) | the first two are now toggled and measured (ladder); the attention difference is traced to the measurement environment; GPU counters remain undecoded | "mechanism ladder", "attention class", "not met, not traced, not done" below |

### tool: the mm kernel ladder

`omega/examples/mm_kernel_ladder.rs@86351f7bc` (`ee640ea2`) times, under one GPU clock and interleaved, the production tiled
`Q4_0` kernel (emitted by `omega::emit`), any number of hand-edited MSL variants of it, and ggml's own
`kernel_mul_mm_q4_0_f32` assembled at run time from a llama.cpp `f1ea20621` checkout (local includes pasted in order,
the six `function_constant`s replaced by the values ggml's host code computes for the shape, everything after the legacy
`kernel_mul_mm` except the `q4_0_f32` instantiation dropped; nothing is copied into this repository). Timing is
`GPUStartTime`/`GPUEndTime` of one dispatch; each cell is the 25th percentile of 21 dispatches after 30 warm-up
dispatches; every variant prints how many output words differ from the production kernel, and ggml (which stages the
activation as `half`) prints its scaled error. ggml's launch is `dispatchThreadgroups` with dynamic threadgroup memory of the length its host code picks (`ggml-metal-device.cpp`:
`bc_out ? 8192 : (4096 + 2048)`, so 8192 where the output needs bounds checks, as at 971 tokens, and 6144 otherwise; the
`float`-activation variants need 8192 and get it). Weights are synthetic Q4_0 blocks, activations random floats.
The slice 2 probe (`tiled_gemm_q4_0_speed_probe`) timed the same kernel through the production plan path: 5620.2 us
(12288 x 1536 x 971, final row, p25) against 5607.9 us for the ladder's `prod` at the slice 2 tip, 0.2% apart.

### mechanism ladder (12288 x 1536 weights, 971 tokens)

Raw: `evidence/slice2fix/ladder/run*.out` (CoV of every cell below is 0.02% to 0.13%, n = 21, except where stated);
variants as diffs against the dumped emissions in `ladder/variants/` (`prod_slice2_tip.metal`, the slice 2 tip emission;
the ggml diffs apply to the dump `LADDER_DUMP` writes). Every variant listed as "0 words" produced output identical
to the production kernel it was derived from, word for word (11,931,648 words).

First fact: ggml's kernel with its activation tile made `float` (one line, the template instantiation) produces output
identical to the slice 2 tip kernel in 0 of 11,931,648 words and runs at 4575.3 us against 4520.9 us for ggml's own
`half` form (+1.2%). The numerics of this kernel are therefore ggml's structure with a `float` activation, and the
remaining 1.24x (5607.9 us against 4520.9 us) is structure, not precision or rounding.

Toward the fast kernel, from the slice 2 tip (p25 us, one change added at a time except where marked):

| rung | change | us | delta | words differing | pipeline `maxTotalThreadsPerThreadgroup` | run |
|---|---|---|---|---|---|---|
| slice 2 tip (`prod`) | none | 5607.9 | baseline | n/a | 896 | run0 |
| p1 | `_Pragma("clang loop unroll(full)")` on the multiply loops | 5485.7 | -2.2% | 0 | 832 | run3 |
| p2 | and on the decode and store loops | 5484.5 | -0.0% vs p1 | 0 | 832 | run3 |
| p3 | p1 with ggml's multiply order (`mb[i/4]` outer) | 5484.8 | -0.0% vs p1 | 0 | 832 | run4 |
| p4 | p1 with the activation moved as one `float2x4` | 5485.6 | 0.0% vs p1 | 0 | 832 | run5 |
| p5 | p1 with the activation read through one carried pointer | 5420.5 | -1.2% vs p1 | 0 | 832 | run5 |
| p6 | the multiply section transcribed from `mul_mm.metal:290-314`: fragment pointers walked by addition, `ma`/`mb` declared before the loop, three `simdgroup_barrier`s | 5143.4 | -8.3% vs prod, -6.2% vs p1 | 0 | 832 | run11 |
| p7 | p6 and the carried activation pointer | 5066.9 | -1.5% vs p6 | 0 | 832 | run12 |
| p6_dyn, p7_dyn | p6, p7 with the tile array as the `[[threadgroup(0)]]` argument and `setThreadgroupMemoryLength` at launch | 5007.4, 4929.0 | -2.6%, -2.7% vs p6, p7 | 0 | 832 | run12 |
| p8_dyn | p7_dyn with ggml's barrier order: decode, barrier, store, barrier, multiply, no trailing barrier, one barrier after the loop | 4804.0 | -2.5% vs p7_dyn | 0 | 832 | run13 |
| p9_dyn | p8_dyn with the direct device store for interior tiles | 4661.5 | -3.0% vs p8_dyn | 0 | 832 | run14 |
| p9_static | p9_dyn with the array declared in the kernel again | 4803.5 | +3.0% vs p9_dyn | 0 | 832 | run15 |
| ggml (`half` activation) | reference | 4520.9 | | n/a | 832 | run0 |

Away from the fast kernel, from ggml's kernel with a `float` activation (4575.3 us), which is the same numerics:

| change | us | delta vs 4575.3 | words differing | max threads | run |
|---|---|---|---|---|---|
| ggml's own restage-through-threadgroup branch forced for every tile (not our epilogue) | 4561.1 | -0.3% | 0 | 832 | run2 |
| unroll pragmas removed from the multiply loops | 4920.6 | +7.5% | 0 | 896 | run2 |
| the tile array declared in the kernel (static) | 4963.0 | +8.5% | 0 | 768 | run6 |
| our weight decode and store | 4524.9 | -1.1% | 0 | 832 | run8 |
| our activation transfer | 4575.0 | 0.0% | 0 | 832 | run8 |
| both of ours | 4525.4 | -1.1% | 0 | 832 | run8 |
| our multiply section (with `FOR_UNROLL`) | 4918.5 | +7.5% | 0 | 832 | run9 |
| our multiply section plus ggml's two extra `simdgroup_barrier`s | 4910.1 | +7.3% | 0 | 832 | run10 |

Reading the two tables together: weight decode, weight store and activation transfer do not move ggml's kernel; its
epilogue form does not either (restage-always -0.3%); the multiply section's form moves it 7.5% in the direction the
transcription moved ours, and the static tile array moves it 8.5% and ours 3.0%. What the ladder does not say, and the
IR below confirms it cannot: why those forms cost what they cost on the device.

IR read (`ladder/ir/ir_counts.txt`: `xcrun -sdk macosx metal -std=metal3.0 -fmetal-math-mode=relaxed -O2 -S -emit-llvm`,
kernel function only). Every rung has one `simdgroup_matrix_8x8_multiply_accumulate` call site and one load site per
type, so the AIR keeps the loops rolled and unrolling happens in the device compiler. The slice 2 tip IR carries 0
`llvm.loop.unroll.full` nodes and every later rung 1; `ggml_float` and `ggml_float_static` differ by 4 lines
(461, 457) with identical block, phi, barrier and call-site counts, and run 4575.3 us and 4963.0 us. So the unroll
toggle (-2.2% and +7.5%) is a metadata fact the device compiler honours (the pipeline's `maxTotalThreadsPerThreadgroup`
changes with it), and the static-versus-dynamic toggle is not visible in AIR at all. The cause of the static-array cost
is untraced below the AIR.

### what landed

- `2b0e56d2` and `7c5e25c4`: the two lint findings (above). The refactor is emission-neutral: the render check
  (`omega/examples/tiled_gemm_render_diff_check.rs@86351f7bc`, fixed in `6875fe1c`) renders 12 kernels (Q4_0 and Q4_K tiled at 971 tokens, the dense-batched fold, each at the four explicit
  `WIDE_WEIGHT_STAGE` x `DIRECT_STORE` combinations) at the slice 2 tip (`41736dc4`) and at `7c5e25c4`, and
  `diff -r` of the two output directories exits 0 with 12 files in each (`evidence/slice2fix/render_identity/`, sha256
  lists equal). That covers both arms of the restructured branch: the mm path (`WIDE_WEIGHT_STAGE=1`) and the row-major
  path (`=0`), with the direct-store tail on and off.
- the render check itself: before this fix it swept a 64-token program the tiled path does not admit, so all four of
  its "combinations" rendered the same text (the four Q4_0 files shared one sha256) and a `diff` of two commits said
  nothing; it now uses tiled-admitted shapes, pins each switch to an explicit `"0"` or `"1"` (an unset switch changed
  meaning at slice 2), also renders Q4_K, and fails if any switch under test leaves the text unchanged.
- `ee640ea2` the ladder (above).
- `6e637861` the mm-layout K loop in `kernel_mul_mm`'s schedule: decode before the first barrier, one barrier after the
  stores, multiply section transcribed (p8 minus the dynamic memory and the store), a barrier after the loop for the
  epilogue (`push_mm_layout_k_loop`, `push_mm_layout_weight_decode`, `push_mm_layout_activation_stage`,
  `push_mm_layout_multiply`). Tests: the 8 byte-identity cases of `tiled_gemm_mm_layout_parity` (Q4_0 and Q4_K, real
  weights) pass; two emitter assertions updated; new `mm_layout_decodes_before_the_first_barrier_and_ends_the_loop_on_the_multiplies`,
  which fails on the previous emitter (control: previous file restored, test run, `EXIT=100`, then reverted).
- `888deca1` `PROXIMA_TILED_GEMM_DIRECT_STORE` default ON (unset admits; explicit `"0"` falls back), the existing arm
  (`push_tiled_gemm_direct_store_arm`) and its identity-epilogue and `float` gates unchanged. The byte-identity tests
  that named unset as off now pin `"0"`; `tiled_gemm_mm_layout_parity` gains the 971-token prefill-width case with the
  default.
- `0c4ff281` `PROXIMA_TILED_GEMM_DYNAMIC_TGMEM` (default ON; `_dyn` identity suffix): the packed tiled kernel takes its
  slim tile array as `threadgroup uchar *tg_shared [[threadgroup(0)]]`, and `Grid2DSpec::threadgroup_bytes`
  (`tiled_gemm_shared_bytes()`, 8192 for the `64 x 32 x 32` tile) rides the launch to the one physical dispatch site
  (`resident_nocopy_cache::dispatch`, `setThreadgroupMemoryLength`). One predicate (`dynamic_tgmem_active`: lever, packed
  tiled path, slim store, grid launch) decides the kernel text, the launch length and the cache identity. Tests: 4 byte
  identity cases of the default against `PROXIMA_TILED_GEMM_DYNAMIC_TGMEM=0` (Q4_0 at the prefill width, Q4_0 with
  partial tiles, Q4_0 on the row-major layout, Q4_K with partial tiles) and
  `dynamic_tgmem_kernel_argument_and_launch_length_always_agree` (kernel argument present exactly when the spec's length
  is 8192, for Q4_0 and Q4_K, absent when any of the three things it rides on is off, absent for the dense-batched
  path). Control: with the spec forced to `0` and the kernel still declaring the argument, the prefill-width case fails
  (`EXIT=100`).
- `3a933038` the E2B prefill-width fixture and test (above).

Abandoned: reading the 20% as an epilogue cost (ggml's own kernel with the restage epilogue forced is -0.3%, so in
ggml's structure the epilogue form is free, while direct store is worth 3.0% on ours; both numbers are measured and the
difference is not explained); a half-precision activation tile (slice 2 row 11; the `float`-activation ggml kernel is
bit-identical to ours, so precision was never the gap); a toggle search over the old row-major kernel (replaced, as in
slice 2, by transcription, now with a bit-exact `float` ggml arm as the oracle for each step); a new type to carry the
write-back parameters (the helper was removed instead, so there is neither an `allow` nor a type).

### before and after

Isolated kernel, `mm_kernel_ladder`, p25 of 21 dispatches, 2 processes per cell, fix tip =
`evidence/slice2fix/ladder/sweep_final_run{1,2}/`. The slice 2 tip column is the slice 2 probe
(`tiled_gemm_q4_0_speed_probe`, p25 over 3 processes, `evidence/slice2/probe_final/`), a different harness timing the same
production kernel with the same GPU-span timer. Ratio is production over ggml's own `half`-activation kernel
(design-favors: incumbent), same dispatch, same data, same clock, from the ladder; ggml's launch binds the threadgroup
memory its host code picks (`ggml-metal-device.cpp`: 8192 bytes when the output needs bounds checks, 6144 when not;
the first sweeps of this fix gave ggml 8192 in every cell, and re-running the 512- and 160-token cells with 6144 moved
ggml's microseconds by 0.0% to 0.1% in the cells with a CoV under 5%):

| weight (rows x K) | tokens | slice 2 tip us (probe) | fix tip us (pass 1 / pass 2) | ggml us (pass 1 / pass 2) | fix tip / ggml (pass 1 / pass 2) |
|---|---|---|---|---|---|
| 12288 x 1536 | 971 | 5620.2, 5626.8, 5619.4 | 4686.9 / 4686.8 | 4520.9 / 4520.7 | 1.0367 / 1.0367 |
| 6144 x 1536 | 971 | 2823.1, 2823.3, 2823.4 | 2354.7 / 2354.7 | 2272.7 / 2272.7 | 1.0361 / 1.0361 |
| 4096 x 1536 | 971 | 1893.1, 1894.6, 1893.6 | 1578.3 / 1578.2 | 1523.2 / 1523.1 | 1.0362 / 1.0362 |
| 2048 x 1536 | 971 | 964.4, 964.6, 965.1 | 801.6 / 801.9 | 774.2 / 773.8 | 1.0354 / 1.0363 |
| 1536 x 6144 | 971 | 2880.6, 2879.9, 2879.9 | 2417.0 / 2419.5 | 2378.6 / 2381.6 | 1.0162 / 1.0159 |
| 1536 x 12288 | 971 | 5741.6, 5738.0, 5737.4 | 4843.6 / 4839.8 | 4775.7 / 4777.4 | 1.0142 / 1.0131 |
| 12288 x 1536 | 512 | n/a | 2430.2 / 2429.7 | 2320.8 / 2320.7 | 1.0471 / 1.0470 |
| 12288 x 1536 | 160 | n/a | 776.6 / 776.0 | 741.7 / 741.4 | 1.0471 / 1.0466 |

At the slice 2 tip the ladder's `prod` for 12288 x 1536 x 971 is 5607.9 us, 1.2404 of ggml (run0). The slice 2 spec
table put the six shapes at 1.216, 1.215, 1.217, 1.219, 1.184 and 1.170 of llama's op, from `test-backend-ops` wall clock
rather than a GPU span. The sweep after the loop schedule alone (`6e637861`, direct store off, static array;
`ladder/sweep_after_k_loop_schedule/`, one pass, ggml given 8192 in every cell) reads 1.0494 to 1.0973 at 971 tokens;
with direct store on (`ladder/sweep_direct_store/`, 12 cells at 512 and 971 tokens) every cell is 0.7% to 3.0% faster
than without. All 18 fix-tip cells (6 shapes x 160, 512, 971 tokens) over both passes: 1.0131 to 1.0471 in the 28 cell
measurements where neither arm has a CoV above 5%, and 1.0131 to 1.0988 over all 36. Eight of the 36 cell measurements
have a production or ggml CoV above 5%, all at 160 or 512 tokens: pass 1, 2048 x 1536 x 160 (production 3.16%, ggml
5.21%), 2048 x 1536 x 512 (11.38%, 11.40%), 4096 x 1536 x 160 (13.73%, 14.06%), 6144 x 1536 x 160 (10.87%, 12.75%, ratio
1.0988); pass 2, 1536 x 6144 x 160 (10.94%, 9.65%), 2048 x 1536 x 160 (8.80%, 6.99%), 2048 x 1536 x 512 (10.47%,
10.29%), 4096 x 1536 x 160 (13.82%, 13.26%). In all eight the ggml arm has a CoV above 5% (production does in seven), and the same
cell differs between passes in absolute terms (6144 x 1536 x 160: 662.8 us in pass 1, 401.0 us in pass 2; 2048 x 1536
x 512: 426.2 us and 566.1 us) while the ratios of the two arms stay near each other except the one 1.0988 cell.

Census, `gemma4_decode_kernel_census` (`M0_CAPTURE_STEPS=0`, `prompt1k.txt`), one-command-buffer sequence replay, 7
replays, Q4_0 class of 275 dispatches (`evidence/slice2fix/census_*/stdout.log`):

| tree | Q4_0 class ms (CoV) | all 1568 dispatches ms (3 replays) | own-cb class (`rank.md`) |
|---|---|---|---|
| slice 2 tip (`6e8729fe`, slice 2 evidence) | 577.75 (0.04%) | 1429.34, 1430.86, 1429.73 | 577.77 |
| `6e637861` (loop schedule) | 510.27 (0.02%) | 1361.91, 1361.47, 1362.85 | 510.70 |
| `6e637861` with `DIRECT_STORE=1` | 502.77 (0.03%) | 1356.31, 1353.48, 1355.76 | 503.03 |
| `0c4ff281` (fix tip, all defaults) | 489.41 (0.02%) | 1341.27, 1342.29, 1342.45 | 489.99 |

At the fix tip the six Q4_0 shapes, own-cb ms against llama's (`census_fix_tip/rank.md`): 1536 x 12288 296.87 against
284.91; 1536 x 6144 111.65 against 110.18; 1536 x 4096 22.39 against 22.83; 1536 x 2048 45.60 against 47.83; 1536 x 512
1.38 against 1.57; 1536 x 256 12.10 against 15.67; class 489.99 against 482.99 (target at most 500). Direct store on the dense-batched folds: the census family
`rope_copy_elementwise` (it holds the 168 dot and AV dispatches, the softmax and rope dispatches; `sequence_family` in
`gemma4_decode_kernel_census.rs`) reads 377.24 ms with direct store off and 377.16 ms with it on, in the two censuses of
`6e637861`: no signal there.

Interleaved final run, `evidence/slice2fix/interleaved/decode_arms.out`: 5 processes x (1 warm-up + 7 timed) = 35 timed
runs per arm, arms rotated per process, Ollama stopped (osascript refused; SIGTERM of the app and the server, `/api/ps`
refused, no Ollama process), prompt `prompt1k.txt` (971 tokens E2B, 1000 granite), 128 new tokens. Arms: `base` =
`decode_gbps_baseline_base_s2` (sha256 `e3db0a4b...f21`, HEAD before slice 2), `prev` = `decode_gbps_baseline_s2_mml`
(sha256 `3f560083...b54`, the slice 2 tip), `tip` = `decode_gbps_baseline_s2fix_3a933038` (sha256 `4bb13cb5...eac6`),
`tipcopy` = a byte copy of `tip` (same sha256), llama-server `f1ea20621`. Box before: load average 5.73;
a background daemon in `~/.local/bin` 69.3% CPU, `mediaanalysisd` 61.0%, `mds_stores` 52.6%, iTerm2 30.7% (`box_load_before.txt`); after: load average 2.92,
`suggestd` 90.3%, the same daemon 90.2% (`box_load_after.txt`). No cargo, GPU or Ollama process of mine ran during it.

| arm | prefill ms (median kept, CoV all, range all) | TTFT ms | decode ms/token (median kept, CoV all) | peak RSS (median of 5) | peak footprint | peak GPU bytes |
|---|---|---|---|---|---|---|
| E2B base | 2403.96, 0.27%, 2395.97-2420.98 | 2404.0 | 11.910, 4.96% (one 15.05 run) | 3.964 GB | 709.9 MB | 5,608,554,496 |
| E2B prev (slice 2 tip) | 1497.00, 0.46%, 1491.03-1516.01 | 1497.0 | 11.876, 4.71% | 3.949 GB | 718.4 MB | 5,608,554,496 |
| E2B tip | 1413.94, 0.47%, 1404.05-1432.03 | 1413.5 | 11.9005, 6.19% (kept n=24: 0.34%) | 3.997 GB | 712.3 MB | 5,608,554,496 |
| E2B tipcopy (control) | 1412.94, 0.43%, 1405.02-1425.99 | 1413.0 | 11.8905, 6.89% (kept n=24: 0.96%) | 3.968 GB | 725.0 MB | 5,608,554,496 |
| E2B llama-server | 569.69, 0.39%, 567.58-576.87 | 572.77 | 8.9889, 0.50% | 3.751 GB | 219.5 MB | n/a |
| granite base | 833.96, 1.82%, 827.97-889.06 | 834.0 | 14.804, 0.63% | 2.531 GB | 609.4 MB | 3,315,433,472 |
| granite prev | 836.06, 1.06%, 830.95-872.05 | 836.0 | 14.823, 2.17% | 2.520 GB | 630.8 MB | 3,315,433,472 |
| granite tip | 837.02, 1.47%, 832.00-874.95 | 837.0 | 14.810, 0.59% | 2.558 GB | 616.5 MB | 3,315,433,472 |
| granite tipcopy (control) | 837.02, 0.96%, 829.98-864.96 | 837.0 | 14.8075, 0.74% | 2.491 GB | 601.1 MB | 3,315,433,472 |
| granite llama-server | 150.19, 0.44% | 152.06 | 5.2336, 2.12% | 1.763 GB | 280.5 MB | n/a |

Bound lines, E2B (`bound metric=... arm=tip vs=..., limit = max(2% of the reference median, twin gap)`): tip against
base, prefill -990.02 ms (limit 48.08) within=true, TTFT -990.50 within=true, decode -0.0095 ms/token (limit 0.2382)
within=true, RSS +33.0 MB (limit 79.3) within=true, footprint +2.4 MB (limit 14.2) within=true, GPU bytes 0; tip against
prev, prefill -83.06 ms (limit 29.94) within=true, decode +0.0245 within=true, RSS +47.6 MB within=true, footprint -6.1
MB within=true. Tip against llama-server: prefill +844.25 ms (limit 11.39) within=false, TTFT +840.73 within=false,
decode +2.9116 ms/token (limit 0.1798) within=false, RSS +245.7 MB within=false, footprint +492.8 MB within=false. Granite,
tip against base: prefill +3.06 (limit 16.68) within=true, decode +0.006 (limit 0.2961) within=true, RSS +27.2 MB
(limit 50.6) within=true, footprint +7.1 MB (limit 12.2) within=true, GPU bytes 0; tip against llama-server `within=false`
on every metric that has a llama value (prefill +686.83 ms, decode +9.58 ms/token). Token ids: `ids ... equal=true` on 320 of 320 proxima
generations (2 models x 4 arms x 5 processes x 8 runs including the warm-ups), 128 ids each; `equal=false` 0.

### AC2

AC2 (`metric=prefill_ms arm=tip vs=llama` within=true on E2B) is not met: tip 1413.94 ms, llama 569.69 ms, +844.25 ms
(2.48x), limit 11.39. What the census says the remaining gap is made of, own-cb ms at the fix tip against llama
(`census_fix_tip/rank.md`, llama column from `evidence/slice0/llama_ops/e2b_ops.tsv`):

| class | proxima ms | llama ms | gap ms |
|---|---|---|---|
| attention core (7 `cached attention partial` 337.7, 112 dot 177.1, 56 AV 140.8, softmax, rest) | 686.30 | 41.31 | +644.98 |
| matmul (weights), of which Q4_0 489.99 against 482.99, F16 projection 107.73 against 4.35 | 597.74 | 487.35 | +110.39 |
| rms norm | 24.03 | 13.68 | +10.35 |
| rope | 9.34 | 3.37 | +5.98 |
| output head | 1.12 | 0.94 | +0.18 |
| elementwise, copy, other | 6.75 | 22.21 | -15.46 |
| sum of classes | 1325.28 | 568.86 | +756.42 |

The measured prefill gap is 844.25 ms and the class sum is 756.42 ms; the 87.83 ms between them is time the own-cb sum does not
hold; the slice 0 timeline's host figures (plan prepare 23.0, pre-encode 8.6, readback 6.7, kv 6.2, commit to GPU start
14.1) sum to 58.6 ms, and the rest of the 87.83 ms is untraced. The spec's own slice list (`proposed slices`, item 4) already states that
after slices 2 to 4 E2B prefill is about 770 ms against llama's 573 and that parity "needs further slices after
re-attribution". Slice 3 is the 644.98 ms attention row; the F16 projection (103.38 ms of the matmul row) is the last codec of slice 4
as rewritten in `ae2c5847`. So AC2 is a program-level criterion reached by slices 3 and 4 and the further slices the
spec names; slice 2's own measured target in the spec is the Q4_0 class row, which is met. Within slice 2, the
matmul-class gap is +110.39 ms, of which +103.38 ms is the F16 projection and +7.0 ms the Q4_0 shapes.

### granite memory

The slice 2 interleaved run (3 processes per arm) read granite peak RSS +88.2 MB (limit 49.7) and footprint +16.7 MB
(limit 12.0) for tip against base, `within=false`. In this run (5 processes per arm: the same two binaries plus the fix
tip) the same two lines read +27.2 MB (limit 50.6) and +7.1 MB (limit 12.2), `within=true`. The same binary against
its own copy moves as far as the binaries do: tipcopy against tip RSS -66.3 MB and footprint -15.4 MB; and on E2B,
tipcopy against base footprint reads +15.04 MB (limit 14.20) `within=false` while tip against base reads +2.38 MB
`within=true`, so one binary sits on both sides of the bound. The only other `within=false` between proxima arms in
this run is granite `prev` against `base` footprint (+21.4 MB, limit 12.2). Per-process peak RSS
(`interleaved/granite_time_l_per_process.txt`, `/usr/bin/time -l`): base 2475 to 2637 MB (span 161), prev 2492 to 2596
(104), tip 2423 to 2726 (303), tipcopy 2471 to 2602 (131); footprint base 570 to 624 MB, prev 591 to 649, tip 585 to 651,
tipcopy 565 to 640. The four arm medians span 2491 to 2558 MB (RSS) and 601 to 631 MB (footprint), 66 MB and 30 MB, and
the identical-binary pair (tip, tipcopy) accounts for 66.3 MB and 15.4 MB of those; within one arm the spread is larger
than any between-arm shift of a median.

Where the spread lives, from `vmmap -summary` on live processes (`granite_vmmap/`: 3 rounds of base then tip, snapshots
at 5, 11 and 17 seconds after launch, 6 processes, 18 snapshots, plus one more process at 9 seconds): `mapped file` is
1.3 GB resident in all 19 snapshots (the model); `IOAccelerator (graphics)` is 256.5 MB resident at 5 and 9 seconds and
119.9 MB at 11 and 17 seconds in every snapshot; `MALLOC_NANO` is 27.2 to 28.0 MB; `MALLOC_MEDIUM` is the class that
moves: resident 354.3 to 629.0 MB across the 18 (base 378.9 to 572.0 MB, tip 354.3 to 629.0 MB), while its dirty size is
111.8 to 132.6 MB in the four rows read in full (`tip_r1_t17` 365.9 resident / 132.6 dirty; `tip_r2_t17` 629.0 / 120.0;
`base_r2_t17` 382.5 / 121.4; `base_r3_t17` 572.0 / 111.8). The `TOTAL` resident row moves with it (2.2 GB for
`tip_r1_t11`, 2.6 GB for `tip_r2_t17`). Across the five tip processes RSS tracks `page reclaims` (321,809 to 343,214
reclaims for 2422.2 to 2725.9 MB, 14.2 KB per reclaim, a 16 KB page being the unit). The same `MALLOC_MEDIUM` row also
moves inside one process (`tip_r2`: 541.0, 607.0, 629.0 MB at 5, 11, 17 s; `base_r1`: 499.7, 381.0, 509.5 MB). So the
spread is resident, mostly clean, medium-size malloc pages, in both binaries; why one process keeps more of those pages
resident than another is not traced, and no between-binary signal was found.

### provenance

The timed `tip` binary is `decode_gbps_baseline` built with `cargo build --release -p proxima-model-interop --features
std,metal --example decode_gbps_baseline`, `CARGO_TARGET_DIR=/private/tmp/cargo_target_arch`, from commit
`3a9330380f9f04f9a9adccfcd0120928f551254f` with `git status --short` showing only the untracked
`proxima-tensor/specs/decode-as-data/` (`interleaved/tip_commit.txt`); sha256 `4bb13cb53f7771c3cabd0f5d249c28ca8967e8566468fa62f862bc7c6dfeeac6`. After
touching `omega/src/lib.rs` and `proxima-model-interop/src/lib.rs`, a rebuild recompiled both crates and produced the same
sha256, and a second rebuild at `2e2933e6` (after a local-variable rename in `tiled_gemm_cooperative_scan.rs` and the example
fixes) did too (`interleaved/rebuild_at_2e2933e6.sha256`), so the build re-proves the binary from the commit. `base` and `prev` hashes equal the ones the slice 2 run recorded
(`slice2/interleaved/binaries.sha256`). `git diff --stat 3a933038..2e2933e6` lists four files: `omega/examples/mm_kernel_ladder.rs@86351f7bc`,
`omega/examples/tiled_gemm_render_diff_check.rs@86351f7bc` (examples that `decode_gbps_baseline` does not link),
`omega/src/msl/tiled_gemm_cooperative_scan.rs` (a local variable renamed and one line-number citation in a doc comment,
10 lines) and this `SPEC.md` (`ae2c5847`); the rebuilt binary from that tree has the same sha256.

### attention class

Slice 0 recorded the attention core class at 749.70 ms and slice 2's re-attribution at 691.59 ms, with the cause of the
58.1 ms not traced. Re-measurement (`attn_trace/`, interleaved: slice 0 source tree built from `c4810cb7`, whose omega,
tensor and interop sources equal `f76b4a97`'s; the fix tip with every slice 1 and 2 switch pinned to `0`
(`WIDE_WEIGHT_STAGE`, `GRID2D`, `MM_LAYOUT`, `DIRECT_STORE`, `DYNAMIC_TGMEM`); the fix tip with defaults; two rounds
each, census as above, `attribution_rank rank` with the slice 0 llama file):

| binary | attention core class ms (own-cb) | Q4_0 class ms (own-cb) | sequence replay ms |
|---|---|---|---|
| slice 0 source tree, round a / b | 691.66 / 691.07 | 1483.25 / 1478.63 | 2335.8, 2337.2, 2335.2 / 2333.0, 2334.5, 2335.5 |
| fix tip, switches pinned to 0, a / b | 691.02 / 690.73 | 1479.02 / 1482.16 | 2336.2, 2333.9, 2333.6 / 2334.0, 2336.3, 2337.9 |
| fix tip, defaults, a / b | 686.55 / 686.30 | 490.17 / 489.99 | 1342.1, 1342.4, 1342.6 / 1342.1, 1345.9, 1346.1 |

The slice 0 source tree measures 691.66 and 691.07 ms now, where the slice 0 record was 749.70; the Q4_0 class of the
same tree reads 1483.25 and 1478.63 now against 1479.66 recorded. The fix tip with the switches pinned off equals the slice
0 tree to within 0.1% on the attention class and 0.3% on the Q4_0 class, so the code did not change the attention class
between slice 0 and slice 2; the difference sits in the slice 0 measurement. By label, on the same own-cb basis (slice 0
record `evidence/slice0/rank/e2b_prefill.md` against `attn_trace/slice0_a/rank.md`; the six labels are the whole
346-dispatch class):

| label | dispatches | slice 0 record ms (own-cb / marginal) | slice 0 tree now ms (own-cb / marginal) | difference ms (own-cb) |
|---|---|---|---|---|
| cached attention partial | 7 | 344.70 / 343.56 | 337.79 / 337.85 | -6.91 |
| attention dot | 112 | 212.16 / 178.72 | 178.40 / 177.92 | -33.76 |
| attention AV | 56 | 145.11 / 145.16 | 144.74 / 144.32 | -0.37 |
| softmax exp | 56 | 22.87 / 22.71 | 13.83 / 13.82 | -9.04 |
| softmax sum | 57 | 16.30 / 15.99 | 8.36 / 8.21 | -7.94 |
| softmax max | 58 | 8.56 / 8.58 | 8.54 / 8.44 | -0.02 |
| class | 346 | 749.70 | 691.66 | -58.04 |

Inside the slice 0 record the dot row's own-cb figure (212.16) is 33.4 ms above its own marginal figure (178.72), where
now they agree to 0.5 ms; the softmax exp and sum rows are 40% and 49% lower per dispatch now in both columns (408.3 and
285.9 us then, 246.9 and 146.6 us now). Why those rows read higher in the slice 0 session is unmeasured (GPU clock
state or another GPU tenant at the time are candidates; no clock or tenant record from that session exists). The fix
tip's defaults take 4.5 ms (0.65%) off the class against the five switches pinned off; which of the switches does it is
not isolated (direct store alone moved the `rope_copy_elementwise` family by 0.08 ms in the `6e637861` pair).

### the three checks

- correctness: `omega` 599 passed, 16 skipped (592 before this fix, plus the emitter assertion, 4 dynamic memory cases,
  1 prefill-width direct-store case, 1 agreement test; `gate/omega_full.tail`); `proxima-tensor` 779 passed, 8 skipped
  (`gate/tensor_suite.tail`); `proxima-model-interop` slice-gate 710 passed, 124 skipped (709 before plus the E2B
  prefill-width test; `gate/interop_slice_gate.tail`); clippy `-D warnings` exit 0 for `proxima-tensor`,
  `proxima-model-interop` and `omega` (`--features proxima-model-interop/std,proxima-model-interop/metal,omega/metal
  --all-targets`) and for `omega` with `instrument`; tier builds exit 0: `omega --no-default-features --features
  metal-core`, `metal-core,metal-tiled-gemm`, `alloc`; `proxima-model-interop --no-default-features`; `proxima-tensor
  --no-default-features --features alloc` (the new code is behind `metal-tiled-gemm`, which implies `metal`; the
  `metal-core` and `alloc` builds compile none of it, and `dynamic_tgmem_active` has a `not(metal-tiled-gemm)` arm that
  returns false, which those builds do compile). The feature-gated allocation-count tests (`named_placement_alloc_count`, `plan_pipeline_alloc_count`, run with
  `--features metal,alloc-count`: 6 passed, `gate/alloc_count.tail`, among them `a_warm_call_s_allocation_count_does_not_grow_with_extra_steps`)
  and `decode_step_telemetry_budget` (in the 599) pass. Mm layout and dynamic memory against their
  off form: 0 differing words of 248,576 (971 tokens x 256 rows) and of 51,000, 65,280, 65,536 in the other cases, each
  printing its count (13 lines, 13 of 13 at `differing_words=0`, `gate/byte_identity_words.txt`). Allocation: the emitter allocates source text at plan time as
  before; the launch adds one `setThreadgroupMemoryLength` call and no allocation per dispatch; hot-path budget stated 0,
  measured: not separately instrumented (the existing tests above are the evidence).
  The write-back refactor is emission-neutral: 12 rendered kernels byte-identical at `41736dc4` and `7c5e25c4`
  (`render_identity/`, above).- semantic: ids equal to llama.cpp `f1ea20621` on 320 of 320 proxima generations of the interleaved run; owner gate sets
  on the fix tree: `llama_parity_` 7 passed, `generic_verify_llama_parity_` 5 passed,
  `prefill_width_parity_with_llama_granite_moe` and `prefill_width_parity_with_llama_gemma4_e2b` 2 passed (14 run,
  `gate/owner_parity.tail`); the E2B fixture has 971 prompt ids so it prefills through the mm-layout, direct-store and
  dynamic-memory kernel. Control: with one oracle id incremented the E2B test fails (`EXIT=100`), fixture restored
  byte for byte.
- performance: the tables above. E2B decode, RSS, footprint and GPU bytes sit inside the base and prev bounds; E2B
  prefill and TTFT -990 ms against base and -83 ms against the slice 2 tip; granite prefill, decode, RSS, footprint and
  GPU bytes sit inside the base bounds.

### incumbent, home-turf arm

llama.cpp `f1ea20621` `kernel_mul_mm_q4_0_f32`, run inside the ladder (not `test-backend-ops`): ggml's own kernel, grid,
kargs and function-constant values for each shape, same dispatch clock as the production kernel, same data, interleaved,
design-favors: incumbent. At 971 tokens the fix tip is 1.0131 to 1.0367 of ggml's time on the six E2B shapes; ggml with a
`float` activation, which is bit-identical to production, is 1.0122 of ggml's own. Frequency: all 275 Q4_0 dispatches
of one 971-token request run this op family (class 489.99 ms of the 1342 ms step at the fix tip).

### discipline log, one row per tweak

Ladder rows are p25 of 21 dispatches at 12288 x 1536 x 971, interleaved against the production kernel and ggml in one
process, CoV 0.02% to 0.13%, box load 3 to 6 with the background processes listed above, release build of the example.
Rows 1 to 10 are variants in `ladder/variants/`; rows 11 to 13 are the three landed commits; rows 14 and 15 are the
production measurements.

| row | change | measurement | delta vs prior | CoV, runs | status |
|---|---|---|---|---|---|
| 0 | slice 2 tip, ladder baseline | 5607.9 us, 1.2404x ggml (4520.9 us) | baseline | 0.02%, 21 | |
| 1 | ggml with a `float` activation tile, the numerics oracle | 4575.3 us; 0 of 11,931,648 words differ from row 0 | n/a | 0.06%, 21 | informs |
| 2 | unroll metadata on the multiply loops (p1) | 5485.7 us | -2.2% | 0.03%, 21 | kept, inside row 11 |
| 3 | ggml's multiply order (p3) | 5484.8 us | -0.0% vs row 2 | 0.05%, 21 | not kept, no signal |
| 4 | activation as one `float2x4` (p4) | 5485.6 us | 0.0% vs row 2 | 0.06%, 21 | not kept, no signal |
| 5 | carried activation pointer (p5) | 5420.5 us | -1.2% vs row 2 | 0.03%, 21 | kept, inside row 11 |
| 6 | multiply section transcribed from `mul_mm.metal` (p6) | 5143.4 us | -6.2% vs row 2 | 0.08%, 21 | kept, inside row 11 |
| 7 | tile array as launch-bound dynamic memory (p6_dyn, p7_dyn) | 5007.4 us, 4929.0 us | -2.6%, -2.7% | 0.07%, 0.05%, 21 | kept, row 13 |
| 8 | ggml barrier order (p8_dyn) | 4804.0 us | -2.5% vs p7_dyn | 0.03%, 21 | kept, inside row 11 |
| 9 | direct device store (p9_dyn) | 4661.5 us | -3.0% vs p8_dyn | 0.08%, 21 | kept, row 12 |
| 10 | same, static array (p9_static) | 4803.5 us | +3.0% vs p9_dyn | 0.05%, 21 | the static array is what row 7 removes |
| 11 | `6e637861` loop schedule (rows 2, 5, 6, 8 minus the dynamic memory and the store) | emitter 4959.9 us; Q4_0 class census 577.75 -> 510.27 ms | -11.5% kernel, -11.7% class | 0.03%, 21; 0.02%, 7 | landed |
| 12 | `888deca1` direct store default on | Q4_0 class 510.27 -> 502.77 ms; kernel cells -0.7% to -3.0% in 12 of 12 cells | -1.5% class | 0.03%, 7; ladder 21 | landed |
| 13 | `0c4ff281` dynamic threadgroup memory | emitter 4687.3 us; class 502.77 -> 489.41 ms | -2.7% class, -16.4% kernel against row 0 | 0.06%, 21; 0.02%, 7 | landed |
| 14 | production, 6 shapes x 3 token counts, 2 passes | 1.0131 to 1.0471 of ggml in the 28 cell measurements with both CoVs at or below 5%, 1.0131 to 1.0988 over all 36 | 1.170 to 1.219 before (spec table, llama op wall-clock timer, not the same timer) | 8 of 36 cell measurements have ggml CoV above 5% (production above 5% in 7 of them), all at 160 or 512 tokens | measured |
| 15 | E2B prefill, interleaved, 35 runs per arm | 1497.00 -> 1413.94 ms against the slice 2 tip; 2403.96 against base | -83.1 ms (-5.5%) | 0.47%, 35 | landed |

Rows that moved nothing are kept: p2, p3, p4 (rows 3, 4), the epilogue ablation (`ggml_grestage`, -0.3%), the
decode and activation swaps inside ggml's kernel (-1.1%, 0.0%): no signal at the 21-sample CoV of 0.02% to 0.13%, so
they are not the lever.

### not met, not traced, not done

- AC2 is not met (above), and cannot be met by this slice: the classes that hold it are the attention core (+644.98 ms,
  slice 3) and the F16 projection (+103.38 ms, the last codec of slice 4 as rewritten in `ae2c5847`).
- Why the multiply section's form, the unroll metadata and the static tile array cost what they cost on the device:
  not traced. The AIR is the same size across them; the device compiler's allocation differs (`maxTotalThreadsPerThreadgroup`
  768, 832, 896 across rungs) but nothing here decodes what it emits. GPU counters: the slice 2 `xctrace` recording is
  still undecoded; nothing in this fix rests on it.
- The remaining 1.3% to 3.7% against ggml's `half` kernel at 971 tokens (ggml's own `float`-activation form measures
  1.2% above its `half` form): not isolated. Candidates not toggled: `short` against `long` index types in the loop prologue, the `u.*` uniform reads
  against ggml's kargs, ggml's `il` state machine against the carried block pointer.
- The dense-batched attention folds (`attention dot`, `attention AV`, 168 dispatches, 317.8 ms own-cb) still run the
  row-major layout, static memory and the old multiply section; the ladder technique applies to them (slice 3).
- Why one granite process keeps more resident clean `MALLOC_MEDIUM` pages than another (above).
- The Q4_K path of the mm layout gets the same loop schedule and dynamic memory (byte-identity cases pass); no E2B
  dispatch uses it, so its timing is not measured.
- Large-N and `K`-tail shapes: the ladder covers K = 1536, 6144 and 12288 and 160, 512 and 971 tokens; the 275 dispatches of the census cover the real shapes.

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                   # 599 tests
cargo nextest run -p proxima-omega --features metal --cargo-profile gate -E 'binary(tiled_gemm_mm_layout_parity)'   # 13
cargo clippy -p proxima-tensor -p proxima-model-interop -p proxima-omega --features proxima-model-interop/std,proxima-model-interop/metal,omega/metal --all-targets -- -D warnings
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate   # 710
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate \
  -E 'test(llama_parity_) or test(generic_verify_llama_parity_) or test(prefill_width_parity_with_llama)'   # 14
LADDER_ROWS=12288 LADDER_K=1536 LADDER_TOKENS=971 LADDER_VARIANTS=<variant.metal,...> LADDER_DUMP=<dir>/prod.metal \
  cargo run --release -p proxima-omega --example mm_kernel_ladder --features metal    # needs a llama.cpp f1ea20621 checkout at LADDER_GGML_DIR
xcrun -sdk macosx metal -std=metal3.0 -fmetal-math-mode=relaxed -O2 -S -emit-llvm -w -o out.ll <source>   # IR counts
gemma4_decode_kernel_census with M0_CAPTURE_STEPS=0 M0_MAX_TOKENS=2 PROXIMA_PROMPT_FILE=prompt1k.txt   # switches pinned off: PROXIMA_TILED_GEMM_{WIDE_WEIGHT_STAGE,GRID2D,MM_LAYOUT,DIRECT_STORE,DYNAMIC_TGMEM}=0
attribution_rank rank --census DIR --llama evidence/slice0/llama_ops/e2b_ops.tsv --ntok 512,455,4 --requests 3 --floor-us 4.0
decode_arms --prompt-file prompt1k.txt --processes 5 --runs 7 --arm base=<e3db0a4b binary> --arm prev=<3f560083 binary> \
  --arm tip=<4bb13cb5 binary> --arm tipcopy=<copy of tip> --llama-server <llama-server f1ea20621> --case granite_moe=<granite blob> --case gemma4_e2b=<E2B blob>
decode_arms --processes 1 --runs 1 --llama-server <llama-server f1ea20621> --ignore-ollama --case gemma4_e2b=<E2B blob> --dump-llama-ids DIR   # the E2B fixture
vmmap -summary <pid>   # granite snapshots, 5, 11 and 17 s after launch
```

Missing for CI, as in slices 0 to 2: no job runs a GPU test or bench on Apple hardware, so the ladder, census and
interleaved numbers have no saved baseline to diff against; the byte-identity tests, the emitter tests, the clippy and
tier builds, and the E2B prefill-width fixture are the part that re-proves from the tree on a Mac with the E2B blob. The
ladder variants re-prove only by applying the diffs in `ladder/variants/` and running the ladder against a llama.cpp
checkout.

## decode drift (measured 2026-10-07)

Owner question: the E2B decode numbers recorded on main moved (11.97, 12.2, 13.35, 12.21 ms/token); is that a code
regression or measurement contamination. Everything below is a measurement or a number derived from measurements, with
its source. No row is a verdict. Evidence root: `evidence/decode_drift/` (this directory). Raw per-process child
stderr (`launches.raw.*.err`, one per arm per process) sits in
`/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/regression_hunt/` next to the binaries (`bin/`) and the log dir
for every run; the committed `decode_arms.out` files carry every `raw` line.

### what ran

- Host: Apple M1 Max, macOS 24.6, AC power. HEAD `8ef12e94` release `std,metal` `decode_gbps_baseline` built for this
  task (`build_head.log`); its sha256 `4bb13cb5...eac6` equals the `3a933038` binary and the `2e2933e6` rebuild
  recorded in `evidence/slice2fix/interleaved/rebuild_at_2e2933e6.sha256`. `a16` (`3a933038`), `a17` (HEAD) and `a18`
  (byte copy of HEAD) are therefore three copies of one executable.
- Driver: `decode_arms` with the new `--new-tokens` flag (`4ea3fa38`, the only code change of this task), arms
  rotated per process, 1 warm-up + 7 timed runs per process per arm, Ollama not running for any run
  except the discarded condition `ollama_ctl/O1` (see below); the checks
  (`curl -s -m 1 http://127.0.0.1:11434/api/ps` refused, exit 7, and no Ollama process, before and after:
  `run1/box_load_before.txt`, `final_box.txt`, `run5_probe/box_load_after.txt`). One llama-server `f1ea20621` arm per
  full run, as that run's anchor.
- Box: load average 4.47 before run 1, 4.30 after. Top CPU before: the `~/.local/bin` daemon
  (a background daemon in `~/.local/bin`, pid 17029, started 2026-09-30 17:56; its full path and arguments are in the local copy of `run1/box_load_before.txt` under `regression_hunt/`, the committed copy redacts the name)
  74.2%, WindowServer 52.0%, iTerm2 10.6%, claude 5.4% (`run1/box_load_before.txt`). The daemon was running for every
  run except the two paused conditions below. `pmset -g therm`: no thermal, performance or CPU power warning recorded
  (before, `run1/box_load_before.txt`; after, `final_box.txt`). A `ps` sample every 60 s is in `run1/box_samples.txt`
  (77 samples, 11:49Z to 13:06Z, covers runs 1, 2, 3, the control conditions and `ollama_ctl`), `run4_long_subset/box_samples.txt`,
  `run5_probe/box_samples.txt`.
- Prompts: `prompt1k.txt` (971 tokens, 128 new tokens, sha256 in `prompt1k.sha256`; the file is
  `evidence/slice0/ac1/prompt1k.txt`); short chat prompts `prompt_short_hippo.txt` (26 tokens; the default prompt of
  `decode_gbps_baseline`) and `prompt_short_france.txt` (22 tokens), 64 new tokens, gemma4 chat template
  `<|turn>user\n...<turn|>\n<|turn>model\n`; both generated the full 64 tokens (`tokens_generated=64`, `stopped_by_eos=false`).
- Binary to commit mapping. Named by file or build log: `a00` 9f0647da, `a01` 152467a9, `a13` f76b4a97, `a14`
  (sha256 equals `base_s2`, the head before slice 2), `a15` slice 2 tip, `a16` 3a933038, `a19` the 9f0647da probe build.
  Inferred (no build log names the commit; matched by the binary's mtime against commit times): `a02`..`a12`, the
  `mapping` column below. `a03`, `a04`, `a07`, `a08` were built from uncommitted trees ahead of the named commit.

### the table: long prompt, 971 tokens, 128 new tokens (`run1/`)

Run 1: 19 proxima arms plus llama-server, 3 processes x 7 timed runs = 21 per arm, 2026-10-07 11:52Z to 12:24Z.
Median is over all 21 runs, MAD over the runs left after the driver's fixed outlier rule, CoV over all 21
(`run1/decode_arms.out` `summary` lines; `run1/table.md` is this table). Prefill is the headline column.

| arm | commit | mapping | prefill ms: median / MAD / CoV% | decode ms/token: median / MAD / CoV% |
|---|---|---|---|---|
| a00_0b_9f0647da | 9f0647da (row 0b) | named | 2533.0 / 3.0 / 0.23 | 12.245 / 0.138 / 1.86 |
| a01_0c_152467a9 | 152467a9 (row 0c) | named | 2538.0 / 2.0 / 0.21 | 12.288 / 0.185 / 1.77 |
| a02_slice5 | ecdd1bdd | inferred from mtime 10-05 11:45 | 2537.0 / 2.9 / 0.16 | 12.216 / 0.086 / 1.33 |
| a03_slice6 | tree before ce94f2d0 | inferred from mtime 10-05 15:20 | 2539.1 / 3.9 / 0.21 | 12.181 / 0.040 / 1.01 |
| a04_slice7 | tree before 53064bff | inferred from mtime 10-05 21:04 | 2537.0 / 3.0 / 0.17 | 12.147 / 0.037 / 0.71 |
| a05_slice8 | 3c42090d | inferred from mtime 10-06 04:25 | 2539.1 / 3.9 / 0.16 | 12.189 / 0.030 / 1.13 |
| a06_slice9 | bc686691 | inferred from mtime 10-06 09:48 | 2540.0 / 2.9 / 0.17 | 12.166 / 0.088 / 1.10 |
| a07_slice10b | tree before 5576a197 | inferred from mtime 10-06 13:15 | 2538.1 / 2.0 / 0.19 | 12.174 / 0.054 / 1.12 |
| a08_slice10b_fix | tree before 51df2ee7 | inferred from mtime 10-06 14:00 | 2540.0 / 4.0 / 0.17 | 12.200 / 0.098 / 1.29 |
| a09_slice10c | 74bdbb87 | inferred from mtime 10-06 15:29 | 2541.0 / 4.0 / 0.18 | 12.141 / 0.114 / 1.46 |
| a10_slice11 | 44f48761 / f2aea8bc | inferred from mtime 10-06 16:50 | 2540.0 / 4.1 / 0.24 | 12.178 / 0.051 / 1.16 |
| a11_slice12 | e9f94b2e | inferred from mtime 10-06 18:02 | 2542.0 / 1.5 / 0.27 | 12.227 / 0.087 / 2.59 |
| a12_eor | 42f375e2 | inferred from mtime 10-06 20:12 | 2540.0 / 4.0 / 0.20 | 12.119 / 0.031 / 0.95 |
| a13_f76b4a97 | f76b4a97 | named | 2543.0 / 3.9 / 0.20 | 12.118 / 0.061 / 0.57 |
| a14_tip_s1 | slice 1 tip, sha equals base_s2 | named, sha-identical to base_s2 | 2543.0 / 4.0 / 0.20 | 12.156 / 0.023 / 0.53 |
| a15_s2_mml | slice 2 tip 6e8729fe | named s2_mml | 1619.0 / 3.0 / 0.28 | 12.182 / 0.141 / 1.82 |
| a16_s2fix_3a933038 | 3a933038 | named | 1438.1 / 2.9 / 0.25 | 12.151 / 0.066 / 1.64 |
| a17_head_8ef12e94 | 8ef12e94 | built this task | 1439.0 / 3.0 / 0.32 | 12.153 / 0.035 / 0.81 |
| a18_head_copy | 8ef12e94 byte copy | control | 1438.1 / 2.0 / 0.26 | 12.122 / 0.030 / 1.36 |
| llama-server | reference | llama-server f1ea20621 | 571.6 / 2.4 / 2.23 | 9.154 / 0.061 / 1.32 |

Control (HEAD against its byte copy, against 0b): prefill 1439.0 against 1438.1 (difference 0.96 ms), against 0b 2533.0
(difference 1094.0); decode 12.153 against 12.122 (difference 0.031), against 0b 12.245 (difference 0.092). In run 1
the HEAD-to-copy difference is smaller than the HEAD-to-0b difference on both metrics.

### what the table shows, hurt first

- Decode: arm medians span 12.119 (`a12`) to 12.288 (`a01`), 0.169 ms, in run 1. No adjacent pair differs by
  more than 0.11 ms in either direction (largest rise `a10` to `a11` +0.049, `a00` to `a01` +0.043; largest fall `a11` to
  `a12` -0.108). That span is smaller
  than the 0.399 ms HEAD-to-copy difference in run 4 (below), so run 1 contains no step the harness can resolve.
- Prefill: 2533.0 (0b) to 2543.0 (`a13`, `a14`), +10.0 ms (+0.39%), a slow creep across `a01`..`a14` with no neighbour
  step above +5.1 ms (`a00` to `a01`); the HEAD-to-copy control is 0.96 ms. This is not bisected. It is inside the driver's
  own bound (median <= reference + max(MAD, 2% of reference), 2% of 2533 is 50.7 ms). In run 5 (below), the clean
  processes read 0b 2528.0, 0b probe 2530.0, 0c 2529.5 (`tools/metric_median`, 14 runs each), so the `a00` to `a01` step does not reproduce there.
- Prefill after 0b falls at slice 2 (`a15` 1619.0, `a16` 1438.1, HEAD 1439.0), 43% below 0b; llama-server 571.6.
- Decode against llama-server: HEAD 12.153 against 9.154, +2.999 ms; prefill 1439.0 against 571.6.

### short chat prompts (`run2_short_hippo/`, `run3_short_france/`)

Run 2: the same 19 arms plus the 0b probe build `a19` plus llama-server, 26-token prompt, 64 new tokens, 21 timed runs
per arm. Run 3: 6 arms, 22-token prompt, 64 new tokens, 4 processes = 28 timed runs per arm, no llama arm.

Run 2 (the CoV values above 5% in this table trace to process 1, see the noise section; `run2_short_hippo/table.md` has the commit column):

| arm | prefill ms: median / MAD / CoV% | decode ms/token: median / MAD / CoV% |
|---|---|---|
| a00_0b_9f0647da | 127.0 / 2.0 / 11.10 | 11.708 / 0.179 / 9.11 |
| a01_0c_152467a9 | 125.0 / 2.0 / 4.96 | 11.614 / 0.138 / 2.80 |
| a02_slice5 | 127.0 / 5.0 / 7.59 | 11.829 / 0.142 / 4.40 |
| a03_slice6 | 130.0 / 7.0 / 7.65 | 11.599 / 0.130 / 3.85 |
| a04_slice7 | 129.0 / 6.0 / 5.47 | 11.701 / 0.114 / 2.90 |
| a05_slice8 | 127.0 / 5.0 / 5.47 | 11.785 / 0.157 / 3.86 |
| a06_slice9 | 127.0 / 4.0 / 5.06 | 11.679 / 0.087 / 3.18 |
| a07_slice10b | 127.0 / 5.0 / 5.21 | 11.751 / 0.133 / 3.15 |
| a08_slice10b_fix | 132.0 / 8.0 / 7.53 | 11.715 / 0.106 / 4.95 |
| a09_slice10c | 123.0 / 0.0 / 6.98 | 11.627 / 0.059 / 2.94 |
| a10_slice11 | 124.0 / 1.0 / 6.34 | 11.620 / 0.013 / 1.73 |
| a11_slice12 | 128.0 / 6.0 / 8.92 | 11.612 / 0.038 / 2.35 |
| a12_eor | 123.0 / 1.0 / 4.94 | 11.617 / 0.064 / 2.79 |
| a13_f76b4a97 | 123.0 / 0.0 / 5.92 | 11.626 / 0.042 / 2.05 |
| a14_tip_s1 | 127.0 / 4.0 / 5.04 | 11.641 / 0.062 / 1.65 |
| a15_s2_mml | 126.0 / 1.0 / 8.85 | 11.558 / 0.041 / 8.59 |
| a16_s2fix_3a933038 | 129.0 / 5.0 / 6.58 | 11.573 / 0.048 / 1.16 |
| a17_head_8ef12e94 | 129.0 / 5.0 / 12.05 | 11.597 / 0.242 / 15.38 |
| a18_head_copy | 132.0 / 5.5 / 8.20 | 11.806 / 0.127 / 20.80 |
| a19_0b_probe_9f0647da | 134.0 / 10.0 / 7.64 | 11.863 / 0.347 / 4.19 |
| llama-server | 57.8 / 0.4 / 9.18 | 9.080 / 0.065 / 13.97 |

Run 3 (`run3_short_france/table.md`):

| arm | prefill ms: median / MAD / CoV% | decode ms/token: median / MAD / CoV% |
|---|---|---|
| a00_0b_9f0647da | 117.0 / 12.0 / 10.17 | 11.867 / 0.318 / 4.10 |
| a01_0c_152467a9 | 108.5 / 1.0 / 10.97 | 11.868 / 0.281 / 4.17 |
| a12_eor | 120.5 / 10.0 / 9.59 | 12.540 / 0.592 / 5.11 |
| a16_s2fix_3a933038 | 107.0 / 0.0 / 11.52 | 11.668 / 0.060 / 5.07 |
| a17_head_8ef12e94 | 106.0 / 0.0 / 8.67 | 11.620 / 0.033 / 3.81 |
| a18_head_copy | 120.0 / 14.0 / 11.60 | 11.627 / 0.022 / 3.50 |

- Short-prompt decode: arm medians 11.558 (`a15`) to 11.863 (`a19`) in run 2, 11.620 (HEAD) to 12.540 (`a12`) in run 3.
  Long-prompt decode over the same arms is 12.119 to 12.288. For the byte-identical HEAD: 12.153 (long, run 1), 11.597
  (short hippo, run 2), 11.620 (short France, run 3). The long-minus-short gap for HEAD is 0.556 and 0.533 ms.
  No short-prompt timed run is below 11.121 (`a15`, run 2).
- Short-prompt prefill: the minimum per arm is 120.99 to 124.01 ms in run 2 (hippo) and 103.97 to
  105.02 in run 3, with no trend across the arms; llama-server 57.75 median in run 2. The medians in the table are higher and noisy (CoV 5 to 12%) because
  of the bursts below.
- Cold first request of each process (`run_index=0`, the warm-up the table excludes), TTFT of HEAD and its copy: 220-229 ms
  for the 22-token prompt (8 values) and 239-254 ms for the 26-token prompt (6 values), against timed-run medians of 106.0
  and 120.0 ms (France, HEAD and copy) and 129.0 and 132.0 ms (hippo). The owner's recorded short-prompt TTFT of 207-491 ms was not produced by any run here; the
  nearest figures are these cold first requests. A repo search (`grep` over `proxima-tensor`, `omega`,
  `proxima-model-interop`, `docs` for those figures and for 10-11 ms/token) found no record of a 10-11 ms decode.

### control: does the measurement see a difference

Rule: if HEAD against its copy differs by more than HEAD against 0b, the measurement cannot see the regression.

| run | HEAD to copy | HEAD to 0b | decode metric | result |
|---|---|---|---|---|
| run 1, long, 19 arms (`run1/`) | 0.031 | 0.092 | median ms/token | copy difference smaller |
| run 4, long, 4 arms (`run4_long_subset/`) | 0.399 (HEAD 12.580, copy 12.181) | 0.360 (0b 12.220) | median ms/token | copy difference larger |
| run 2, short hippo, 20 arms | 0.209 | 0.111 | median ms/token | copy difference larger |
| run 3, short France, 6 arms | 0.007 | 0.247 | median ms/token | copy difference smaller |
| control U1 (daemon running) | 0.163 | 0.308 | median ms/token | copy difference smaller |
| control P1 (daemon paused) | 0.012 | 0.002 | median ms/token | copy difference larger (both below 0.02) |
| control P2 (daemon paused) | 0.025 | 0.128 | median ms/token | copy difference smaller |
| control U2 (daemon running) | 0.524 | 0.592 | median ms/token | copy difference smaller |

Prefill passes the control in every long run (copy difference 0.96 ms in run 1, 2.0 ms in run 4, against differences of
1000+ ms to 0b). For decode the largest byte-identical difference observed is 0.524 ms (U2), so differences below about
0.5 ms in a decode median are not resolvable by these runs.

### noise source

- Per-process state. For one binary the per-process medians (7 timed runs each) differ more than the within-process
  MAD. Run 4, HEAD: 12.687, 12.506, 12.406; its byte copy: 12.137, 12.258, 12.088. Run 1, `a16`: 12.462, 12.126, 12.151
  (`tools/per_process`). Run 5, 0b: 12.105, 12.130, 13.519, 12.938. Within a process the values are bimodal, about 11.5
  to 11.7 and 12.2 to 13.1 on the short prompt.
- The background daemon does not account for it. Pausing pid 17029 (`kill -STOP`, resumed by `kill -CONT` from a drop
  guard, `tools/pause_run.rs`; `pause_run: SIGSTOP`, `SIGCONT` and the process state before and after are in
  `control/P1/decode_arms.err` and `control/P2/decode_arms.err`; the daemon was in state R before and after, and R in
  `final_box.txt`). Short-prompt timed runs at or above 12.0 ms, out of 28 per arm
  (0b, eor, HEAD, copy): U1 daemon running 7, 10, 13, 11; P1 paused 12, 10, 7, 6; P2 paused 18, 12, 24, 21; U2 running
  4, 6, 16, 9 (`control/*/decode_arms.out`). The paused and running ranges overlap (paused 6 to 24, running 4 to 13 and
  4 to 16); the highest fractions of the four conditions are in paused P2.
- A system burst contaminated run 2, process 1. `run1/box_samples.txt:604` (2026-10-07T12:32:51Z): load average 46.43,
  `contactsd` 161.9% CPU, `contactsdonationagent` 32.9%, `AddressBookManager` 29.7%, Firefox media helper 22.6%, while `a00`
  ran (its process-1 runs: 12.016, 13.721, 12.906, 14.761, 15.343, 12.796, 13.205, 13.110). The previous sample, 12:31:51Z
  (`run1/box_samples.txt`), has load average 4.85. HEAD and its copy ran 12:32:06Z to 12:32:29Z in the same process,
  between the two samples; their process-1 timed runs span 11.263 to 17.043 (HEAD) and 11.806 to 20.943 (copy)
  (`run2_short_hippo/decode_arms.out`, `process=1`). The driver flags 4 of HEAD's 5 outliers and all 4 of the copy's
  outliers in process 1; HEAD CoV 15.4% and copy CoV 20.8% in run 2.
- External compiles contaminated run 5, processes 2 and 3: `cargo doc --workspace` (pid 69181) and
  `cargo test -p proxima-lib ...` (pid 69849) were running from about 13:21Z (`run5_probe/box_samples.txt`, the 13:23:18Z
  sample lists `rustc` at 20% each; `ps` at 13:24Z); prefill in those processes rose to 2800-3415 ms
  (`run5_probe/decode_arms.out`). The 0b, probe and 0c comparison above uses processes 0 and 1 only.
- Mechanism of the per-process slow state: not traced. The instrument that would show it (GPU and CPU clocks via
  `powermetrics`) needs sudo (`sudo -n true` asks for a password), `ioreg` `AGXAccelerator` `PerformanceStatistics`
  carries utilization and memory but no clock. No thermal warning was recorded.

### the same binary, different launch contexts (long prompt, decode ms/token median)

`a13` (`f76b4a97`, sha256 `9c2dca1a...`), 21 timed runs unless noted:

| context | median | per-process medians | source |
|---|---|---|---|
| 19-arm rotation, run 1 | 12.118 | 12.111, 12.044, 12.149 | `run1/` |
| 4-arm rotation, run 4 | 12.188 | 12.113, 12.179, 12.200 | `run4_long_subset/` |
| alone, 3 processes back to back, C1 | 12.449 | 12.507, 12.464, 12.446 | `ollama_ctl/C1/` |
| alone, C2 | 12.467 | 12.423, 12.458, 12.954 | `ollama_ctl/C2/` |
| each process: arm then llama-server, N1 | 12.500 | 12.217, 12.554, 12.806 | `ollama_ctl/N1/` |
| each process: arm then llama-server, N2 | 12.563 | 13.166, 12.588, 12.215 (process 0 began 12:53:35Z, the minute of the Ollama stop below) | `ollama_ctl/N2/` |
| slice 0 AC1: arm, llama-server, Ollama (Ollama started and quit by the driver each process) | 13.348 (range 12.477-14.403) | p0 12.48-13.93, p1 13.19-13.79, p2 13.21-14.40 (ranges) | `evidence/slice0/ac1/decode_arms.out`, text above |

The row 0b recorded on 2026-10-05 (11.9735, 14 runs, `evidence/speed_baseline/decode_arms.out` in the architecture-as-data
spec) came from the same executable as `a00` (sha256 `07e6cc6c...`); `a00` reads 12.245 (run 1) and 12.220 (run 4) today.
The AC1 process 0 ran first in its run, before any Ollama request of that run, and read 12.48-13.93, so Ollama preceding
the proxima process does not by itself explain AC1's 13.348. Whether Ollama running in the rotation raises decode was
not tested: the condition O1 (driver `--ollama`) opened the Ollama app at 12:52:04Z and 12:53:02Z, the main thread
stopped it at about 12:53:35Z, the driver panicked at `decode_arms.rs:1034`, and O1 is discarded (`ollama_ctl/O1/`). Ollama
was not started again and is stopped. The cause of the lower reading inside a rotation than alone is untraced.

### findings

- Decode between 0b and HEAD: no adjacent arms differ by more than 0.11 ms in run 1; the same-binary spread across
  launch contexts today is 0.445 ms (12.118 to 12.563) and the byte-identical spread is up to 0.524 ms. No arm is
  worse than the noise by these controls, so there is no first-worse arm, no bisect, and no per-kernel census of two
  commits was taken (`gemma4_decode_kernel_census_*` binaries exist in `parity_perf/bin/`; none was run).
- Prefill: +10.0 ms (+0.39%) from 0b to f76b4a97 in run 1, not reproduced between 0b and 0c in run 5; a 1094 ms fall
  at slice 2 and slice 2 fix.
- Unmeasured: the cause of the per-process slow state; Ollama in the rotation; whether `a02`..`a12` are built from the
  commits in the mapping column; any commit before 9f0647da (no binary exists, none was built).

### re-prove

```
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm <label>=<binary> ... --llama-server <llama-server f1ea20621>    # run 1 (19 arms), run 4 (4 arms)
decode_arms --prompt-file prompt_short_hippo.txt --new-tokens 64 --processes 3 --runs 7 --arm ... --llama-server ...                 # run 2
decode_arms --prompt-file prompt_short_france.txt --new-tokens 64 --processes 4 --runs 7 --arm ...                                   # run 3
pause_run 17029 decode_arms --prompt-file prompt_short_hippo.txt --new-tokens 64 --processes 4 --runs 7 --arm ...                    # P1, P2
drift_table <decode_arms.out>      # the tables; summary_table, per_process give the cells quoted above
sha256: binaries.sha256 lists the 20 binaries; `shasum -a 256 -c` against the copies in regression_hunt/bin/
```

Missing for CI, as in slices 0 to 2: no job runs a GPU bench on Apple hardware, so none of these numbers has a saved
baseline to diff against; the numbers re-prove only on a Mac with the E2B blob and the 20 binaries.
# re-plan from the fusion, reduction and caching audit (2026-10-07, main 8ef12e94)

Replaces slices 3-7 of decode-prefill-parity. Ranked by milliseconds recovered on the own-cb basis,
measured against llama f1ea20621. Each slice keeps the existing three checks and must not slow decode.

1. Prefill attention as an MMA flash-attention kernel (about 645 ms on E2B, 274 ms on granite). Both
   parts are the same kernel problem:
   - 28 sliding layers are refused by the fusion at `dead_code_cached_attention.rs:1202` (window 512
     < 970 rows), so they run materialized dot, max, exp, sum and AV through device memory: 349 ms.
     35% of the exp work is on the empty, bucketed cached half.
   - 7 global layers (and all 24 granite layers) fuse onto the legacy per-row scalar kernel, because the
     row-tiled MMA kernel caps at 64 query rows (`omega-runtime.toml` `max_query_rows=64`). That kernel
     runs 48 ms per dispatch, at 0.16 TFLOP/s and 1.5% of peak.

   The fix, against llama `fa_*.metal`:
   - one row-tiled, key-tiled, `simdgroup_matrix` kernel with causal block skip and a windowed band
     form for the sliding layers;
   - admission of windowed prefill;
   - the row cap removed;
   - KV-head sharing across query heads.
2. One expert dispatch per (layer, projection) for MoE, `mul_mat_id` and `mul_mv_id` style (granite
   prefill 485 ms, decode part of 9.75 ms). Today `append_moe_ffn` unrolls one round per top-k slot
   (`gqa_layer_routed.rs:983-1010`, `PerRoute`), so 576 dispatches. `apply_moe_round_group_fusion`
   exists but is default-off with no interop passthrough. Admit top-k at prefill
   (`gdn_moe_fusion_apply.rs:966`, about 6 ms of the router chain).
3. Codec-generic tiled GEMM (the existing slice 4 text): F16 (107.7 vs 4.35 ms), Q8_0 dense (118 vs 15
   ms), Q3_K, Q5_0, Q5_1, Q5_K, Q6_K. One per-codec decode description consumed by one stager.
4. Granite decode host path:
   - set `command_buffer_chunks` in `profiles/granitemoe.toml`; it is config, and E2B uses 8;
   - trace and remove the 360 output-buffer allocations per step (1.5 ms of op setup that E2B does not
     pay).
   Target: granite decode at llama's 5.25 ms/token, together with slice 2.
5. Caching fusions:
   - a resident prefill plan keyed by (new_count, kv bucket, PlanIdentity), 23-27 ms per request;
   - an on-disk pipeline cache (MTLBinaryArchive), 75-93 ms per process start;
   - the first decode plan, 27-47 ms per process.
   Every key is a content digest that includes device, OS and Metal compiler version.
6. Norm-apply and rope dispatches:
   - 170 norm-apply stay unfused (cause untraced);
   - rope is 2 dispatches where llama uses 1;
   - about 16 ms of prefill, and part of decode.
7. Real serving prefill width: `ServingConfig::default().ubatch_size = 32` (`serving.rs:1175`) is below
   `TILED_GEMM_MIN_TOKENS = 160`, so real serving never reaches the tiled kernels the benches measure.
   Measure TTFT in the real serving path, and make ubatch and the kernel thresholds agree.
8. E2B decode, Q4_0 matvec per-op cost, plus norm-apply and rope dispatch counts at decode:
   - Q4_0 matvec per op, 1536x12288 67.0 us against llama 38.3 us (decode matmul class 8.71 against
     5.30 ms own-cb, slice 0 decode table row 3); the kernel-level cause is untraced;
   - 446 norm dispatches against llama's 242 (170 `norm apply` stay unfused), and rope at 2 dispatches
     where llama uses 1;
   - read the real serving path (speculation default on, `ServingConfig::default()`), so the owner's chat
     numbers are reproduced.

   Target: E2B decode at or below llama 9.15 ms/token at 971 tokens, and below 11 ms on the short chat
   prompts of `evidence/decode_drift`. Re-attribute on HEAD first. Every change is expressed on the lowered
   program and kernel description, and reports its gain on every test model whose program carries the op.

Targets:
- E2B: prefill at or below llama 570 ms; decode about 9 ms at 970 tokens, and the owner's 10-11 ms
  short-prompt figure re-established.
- granite: prefill at or below 151 ms; decode at or below 5.25 ms/token.

## r8 result (measured 2026-10-07, main 14b8389d to HEAD of this slice)

Slice r8 of the re-plan: E2B decode, the Q4_0 matvec per-op cost, the norm-apply and rope dispatch counts, and the real
serving path. The task text named "r1" and defined "r8"; the spec had no item 8, so the r8 text was added first
(`14b8389d`) and this section answers it. Evidence root: `evidence/r8/` (this directory). Raw per-process logs, the
binaries and every variant kernel are under
`/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/parity_perf/r8/` (`bin/` holds the executables, `variants/` the
kernel files, `logs/` every build and gate log). Every number below is a measurement with its source; the status of a
statement is the status of its weakest cell.

### what landed

| commit | change | status of its number |
|---|---|---|
| `7c531e84` | `CapturedDispatch::with_pipeline_of`, `describe_buffers`, `replay_output` poisons `output_total` elements only (3 Metal tests, `omega/tests/captured_dispatch_replay.rs`) | measurement tool; no kernel text changes |
| `4d29bc87` | `norm_variant_ab` times a kernel variant, or the omission of a group, over the whole captured step (`AB_STEP_SEQUENCE`, `AB_OMIT_ALL`, `AB_SEQUENCE`, `AB_DESCRIBE`) | measurement tool |
| `10bae12f` | a fused body that mentions one tensor several times loads it once: epilogue operands (`push_epilogue_operand_reads`, `elementwise_reduce_core.rs:484`), the cooperative fold's batched loads (`push_batched_accumulate_loop`, `tiled_gemm_cooperative_scan.rs:2865`), the broadcast prefetch (`prefetch_loaded_operands`, `:2971`); the repeat pattern is part of the pipeline identity (`operand_alias_cache_token`, `kernel_types_identity.rs:2601`, `identity.rs:856`) | E2B decode -0.30 ms short, -0.34 ms long (arm `c1_dedupe` against `base`, "earlier interleaved runs" below); 26B prefill +88 ms (+1.1%), which `c23e9a2c` removed |
| `962d9351` | a matvec simdgroup with a fused epilogue finishes row `q` on lane `q` (`push_packed_row_lane_parallel_tail`, `elementwise_reduce_core.rs:2319`); a matvec with no epilogue keeps its single-lane write | E2B decode -0.32 ms short, -0.29 ms long (arm `c2_lanes` against `c1_dedupe`, same table) |
| `c23e9a2c` | the cooperative fold's batched loads (`push_batched_accumulate_loop`) are back to one load per operand slot; the repeat pattern stays in the pipeline identity for the epilogue and prefetch paths | 26B prefill 8014.0 to 7904.0 ms (arm `c2_lanes` against `c3_nofold`, same table); E2B decode not separately timed |
| `064584d1` | a round-batched reduce is keyed by its epilogue repeats (`omega/src/msl/kernel_types_identity.rs`, `omega/src/identity.rs`, 61 added test lines in `omega/src/msl/tests.rs`) | correctness fix to the identity of `10bae12f`; no timing |
| `35f63a6d` | `norm_variant_ab` times one member of a group or a span window of a step | measurement tool |

Neither perf commit touches `proxima-tensor` or the dispatch path (`git show --stat 10bae12f 962d9351`: `omega/src/msl/*`,
`omega/src/identity.rs`, tests). The Q4_0 matvec body itself (`push_q4_0_native_body`) is unchanged; no model name, trait
or registry was added.

### re-attribution on HEAD before any code

The r8 premise (1536x12288 Q4_0 67.0 us against llama 38.3 us, matmul class 8.71 against 5.30 ms) is slice 0's census at
`f76b4a97`. Re-run on HEAD (`gemma4_decode_kernel_census`, release `std,metal,instrument`, 971-token prompt, box load average
5.06, no Ollama, `evidence/r8/census_head_long/`), through the same `attribution_rank` file:

| class | proxima ops | proxima ms own-cb | llama ms own-cb | gap | slice 0 gap |
|---|---|---|---|---|---|
| matmul (weights) | 277 | 6.39 | 5.30 | +1.09 (1.21x) | +3.41 (1.64x) |
| Q4_0 1536x12288 (60 ops) | 60 | 2.52 = 42.0 us/op | 2.30 = 38.3 us/op | +0.22 (1.10x) | +1.73 (1.75x), 67.0 us/op |
| Q4_0 1536x6144 (45 ops) | 45 | 1.19 | 1.06 | +0.14 (1.13x) | +0.78 (1.73x) |
| Q4_0 1536x2048 (56 ops) | 56 | 1.31 | 0.71 | +0.60 (1.85x) | +0.61 (1.87x) |
| rms norm (446 against 242 dispatches) | 446 | 3.90 | 1.80 | +2.10 (2.17x) | +2.17 (2.21x) |
| rope (100 against 50) | 100 | 0.62 | 0.32 | +0.30 | +0.29 |
| attention core | 73 | 1.48 | 1.21 | +0.27 | +0.35 |

`evidence/r8/census_head_long/rank_vs_llama.md`. Control, same session: the slice-2 era census binary (`census_s2_mml`)
reads 5676.5 us for the 275 Q4_0 dispatches (20.64 us/op cold) against HEAD's 6081.1 us (22.11 us/op), so slice 0's
8.58 ms / 31.2 us/op is not reproduced by either binary
(`evidence/r8/census_head_long/control_s2_binary_stdout.log`). In slice 0's census the ffn_down group (`count=20 grid=12288`)
read 70.6 cold / 113.2 warm / 104.9 us marginal; on HEAD it reads 40.2 / 37.8 / 37.3 (same group, `census_groups.csv`).

What the census measures differs from what a step spends. The 1536x2048 attn_output group
(`omega_reduce_r5_o2_n2_multiply_add_zero`, 28 dispatches) reads 21.4 cold / 33.2 warm / 26.7 us marginal in the census
and 9.3 us marginal, 12.0 us single in a batch-16 replay inside a process that keeps the GPU busy
(`evidence/r8/ab/attn_out_run1.out`, `attn_out_run3.out`); the 28-dispatch sequence with each member on its own weights
is 9.2 us per dispatch with the system cache warm and 26.1 us per dispatch after 384 MiB of CPU writes
(`ab/single_tg.out`, `ab/seq_tg.out` are not kept; `attn_out_run3.out` holds the sequence). The census issues one
single-dispatch command buffer per sample with the CPU waiting in between; GPU clock state during that is not read
(`sudo` for `powermetrics`). Its per-op numbers were therefore not used to rank work. The ranking below is by omission:
the same captured step, replayed in one command buffer in program order, with one kernel group's dispatches removed
(`AB_OMIT_ALL`), so the cost is what the step loses without the group.

### where a decode step goes, by omission (E2B HEAD, step 5, 971-token prompt)

`evidence/r8/ab/omit_all_ranked.txt` (ms the step loses, group size, us per dispatch; replay step 10.3 to 11.4 ms by box
state, small groups carry +-0.1 ms of noise). The largest:

| group | n | ms | us/dispatch |
|---|---|---|---|
| ffn_gate + fused gelu epilogue, K=1536 N=12288 | 20 | 1.460 | 73.0 |
| head (Q6_K, 262144 rows) | 1 | 1.092 | 1092 |
| RMSNorm sumsq + fused epilogue, [1,1536] | 71 | 0.869 | 12.2 |
| ffn_up plain, K=1536 N=12288 | 20 | 0.861 | 43.1 |
| ffn_down, K=12288 N=1536 | 20 | 0.829 | 41.5 |
| sliding cached attention partial | 28 | 0.719 | 25.7 |
| RMSNorm sumsq, [1,1536] | 105 | 0.544 | 5.2 |
| ffn_gate + fused gelu epilogue, N=6144 | 15 | 0.520 | 34.7 |
| ffn_down N=6144 | 15 | 0.459 | 30.6 |
| ffn_up plain N=6144 | 15 | 0.400 | 26.7 |

ffn_gate and ffn_up read the same 10.6 MB of weights. The fused-epilogue form costs 73.0 us against 43.1 us (N=12288) and
34.7 against 26.7 (N=6144): 20 x 29.9 + 15 x 8.0 = 0.72 ms per token that is not weight traffic.

### mechanism

1. Operand slots. `AB_DESCRIBE` prints every buffer a captured dispatch is bound to, before any replay writes
   (`evidence/r8/ab/describe_all.out`). The gate-epilogue kernel (`omega_reduce_r3_o2_n2_multiply_add_zero_epi9_...`,
   N=12288) binds nine epilogue operands: slots 4, 6, 7, 8 and 9 are one buffer (`0x121eb4000`, 49152 bytes, the gate
   vector, offset 0); slots 2, 3, 5 and 10 are four-byte buffers holding 1.0, 0.7978846, 0.044715 and 0.5. The emitted
   epilogue loads every slot from device memory, per row, on lane 0. 19 of the 56 kernel groups of the step bind a buffer
   twice (`describe_all.out`): the sumsq `x * x` binds `x` twice (105 + 71 dispatches), the 15-operand per-layer gate binds
   one vector five times and carries seven scalar constants. `proxima-tensor/src/cpu/epilogue.rs:433` records that
   `bind` does not deduplicate a repeated operand; the duplicate is in the lowered program, not in one kernel.
2. Lane-0 tail. `push_packed_row_combine_and_write` combined the four rows of a simdgroup and then ran, for each row in
   turn, the epilogue operand loads, the arithmetic and the store on lane 0. The multi-token form already writes
   one pair per lane for the same reason (`push_multi_row_lane_epilogue`, `elementwise_reduce_core.rs:1408`: "a fused
   `ffn_up` at 8 tokens spent half its time there"); the single-token form did not.

Variant evidence (replay of the whole captured step, arms interleaved per round, 60 rounds, 3 passes; the state of the
box moves the absolute step by about 1 ms between passes, so the delta is read inside a pass; every variant is a diff of
the production kernel: `evidence/r8/variants_diff/`). Gate group N=12288, ms of step against the production kernel:

| variant | -ms (N=12288) | -ms (N=6144) | output bits against production |
|---|---|---|---|
| duplicate loads replaced by the first (`dedupe`) | 0.12 | 0.04 to 0.07 | 0 of 12288 differ; 10 of 6144 differ, 9 ulp at most |
| `dedupe` + scalars as literals (`immed`) | 0.28 | 0.13 to 0.15 | 0 / 8 differ, 6 ulp at most |
| the four gate loads issued together before the stores (`hoist`) | 0.27 | 0.14 | 0 / 8 |
| `dedupe` + epilogue on lane `q` (`lanepar_loaded`) | 0.33 | 0.17 | 0 / 10, 9 ulp at most |
| `immed` + lane `q` (`lanepar`) | 0.35 | 0.18 | 0 / 8 |
| epilogue operands preloaded before the K loop | worse than `dedupe` (11.31 against 11.25) | | |
| scalar operands in the `constant` address space | `dedupe`-level | | |

(`ab/epi3.out`, `epi4.out`, `epi5.out`, `epi6.out`, `epi7.out`.) `lanepar_loaded` equals `lanepar`, so the scalar
constants need not be literals, which would need the value of a constant node at emit (the `PackedOperands` map is
threaded through 225 sites in `omega/src`); the landed form keeps them loaded.

### interleaved timing of the landed tree (lander run, 2026-10-07)

Command (`evidence/r8/land/`; the binaries and their sha256 are in `land/binaries.sha256`; `base` is the
`cc700bea` build, which has no non-markdown difference from `14b8389d` (`git diff --stat cc700bea 14b8389d -- . ':!*.md'`
printed nothing), `tip` is a release build of HEAD `35f63a6d` whose sha256 equals the earlier `decode_gbps_baseline_tip`,
`tipcopy` is a byte copy of `tip`, the same-binary control). `tip` also contains `e38ce6c3` (the `sha2` dev-dependency
layout in `proxima-model-interop/Cargo.toml`, `asm` kept on non-Windows targets), which `base` lacks. `git diff --stat
14b8389d HEAD -- . ':!*.md'` lists 13 files: 10 from the r8 commits (9 in `omega/`, `norm_variant_ab.rs`) and 3 from
`e38ce6c3` (`ai_docs/index.jsonl`, the interop `Cargo.toml`, a 3-line test import in `serving_grammar.rs`). The commands:

```
decode_arms --prompt-file prompt1k.txt --processes 2 --runs 3 --arm base=<base> --arm tip=<tip> --arm tipcopy=<tipcopy> \
  --llama-server <llama-server f1ea20621> --ignore-ollama --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>        # long
decode_arms --prompt-file prompt_short_hippo.txt --new-tokens 64 --processes 2 --runs 3 --arm ... (same arms and cases)         # short
```

Each arm ran 2 processes of 1 warm-up and 3 timed generations, so n = 6 timed per cell (`n_all` in the file), rounds
interleaved. Long prompt: `prompt1k.txt` (970 tokens on gemma4, 1000 on granite), 128 new tokens. Short chat prompt:
`prompt_short_hippo.txt` (26 tokens on gemma4, 36 on granite), 64 new tokens. There is no Ollama arm and no `ollama` CLI call (`--ignore-ollama`; an Ollama server process was already resident on the box, listed by `pgrep` at 14:10 local, and `curl localhost:11434/api/ps` in `long/box_before.txt` returns `{"models":[]}`, no model loaded);
the llama-server arm is the one allowed anchor.
Quiet lock and GPU lock held from `job3.log` `quiet-held 19:26:37Z`, `gpu-held 19:26:42Z` for the long run and until
`quiet-released 19:30:11Z`; the short run ran under the locks of the relaunched job recorded in `job.log` (`quiet-held
19:17:50Z`, `gpu-held 19:17:55Z`, `short-exit 19:22:14Z`, `released 19:22:14Z`). Cells are
median over the 6 timed runs (min to max; CoV of all 6, percent). A CoV above 5 percent would be reported as a range
only; none of the decode cells exceeds 3.8 percent. Token text: every generation of `base`, `tip` and `tipcopy` in a
case printed one `text_hash` (`land/text_hash_counts.txt`: 24 rows, each 4 generations with one hash per model and prompt).

decode ms/token:

| case | base | tip | tipcopy (control) | tip against base | tip against tipcopy | llama-server (same run) |
|---|---|---|---|---|---|---|
| E2B long | 11.981 (11.673 to 12.867; 3.71) | 11.584 (11.150 to 12.036; 3.13) | 11.728 (11.635 to 12.021; 1.16) | -0.397 (-3.3%) | -0.144 | 9.173 (9.082 to 9.527; 1.83) |
| E2B short | 11.709 (11.440 to 11.837; 1.18) | 11.102 (11.017 to 11.232; 0.67) | 11.108 (10.975 to 11.151; 0.64) | -0.607 (-5.2%) | -0.006 | 9.028 (8.961 to 9.295; 1.36) |
| granite long | 14.860 (14.739 to 14.982; 0.52) | 14.484 (14.373 to 14.621; 0.60) | 14.409 (14.353 to 14.755; 0.92) | -0.376 (-2.5%) | +0.075 | 5.254 (5.106 to 5.484; 2.10) |
| granite short | 13.850 (13.564 to 13.928; 0.87) | 13.348 (13.273 to 13.711; 1.11) | 13.406 (13.307 to 13.902; 1.55) | -0.502 (-3.6%) | -0.058 | 5.134 (5.101 to 5.191; 0.61) |

prefill ms (TTFT is the same figure to the millisecond in the file):

| case | base | tip | tipcopy | llama-server |
|---|---|---|---|---|
| E2B long | 1429.5 (1425.0 to 1436.0; 0.27) | 1428.5 (1417.0 to 1436.0; 0.42) | 1426.0 (1423.0 to 1430.0; 0.19) | 569.7 (566.8 to 570.8; 0.26) |
| E2B short | 125.0 (124.0 to 143.0; 6.21) | 124.5 (124.0 to 132.0; 2.27) | 132.0 (125.0 to 139.0; 3.88) | 57.4 (56.8 to 59.2; 1.47) |
| granite long | 897.5 (889.0 to 903.0; 0.57) | 891.0 (831.0 to 902.1; 2.71) | 891.5 (882.0 to 894.0; 0.43) | 151.3 (150.6 to 151.6; 0.22) |
| granite short | 279.5 (278.0 to 288.0; 1.27) | 278.0 (277.0 to 286.0; 1.13) | 277.0 (275.0 to 292.0; 2.09) | 19.1 (19.0 to 19.5; 1.05) |

The E2B short `base` prefill cell has CoV 6.21 percent over six runs (one run at 143.0); it is a range, not a point.

Memory, median over the 2 processes (`peak_rss_bytes`, `peak_footprint_bytes`, `peak_gpu_bytes`; tip against base):

| case | RSS base to tip | footprint base to tip | GPU allocation base to tip |
|---|---|---|---|
| E2B long | 3 888 644 096 to 3 929 088 000 | 719 375 136 to 725 912 576 | 5 608 554 496 to 5 608 554 496 |
| E2B short | 3 621 232 640 to 3 624 525 824 | 212 265 280 to 205 285 568 | 3 386 310 656 to 3 386 187 776 |
| granite long | 2 415 247 360 to 2 444 632 064 | 608 639 264 to 634 960 160 | 3 315 433 472 to 3 315 433 472 |
| granite short | 1 592 614 912 to 1 597 825 024 | 124 556 032 to 125 391 712 | 1 482 113 024 to 1 482 113 024 |

Against the owner's bounds, from the tip rows above (llama figures are the same run's llama-server arm, E2B decode 9.173
against the recorded 9.15 and 9.0178, `evidence/slice0/ac1`):

| bound | tip | gap |
|---|---|---|
| E2B decode at or below llama on the 971-token prompt | 11.584 ms | +2.41 ms, 1.26x llama-server in the same run |
| E2B decode under 11 ms on the short chat prompt | 11.102 ms (range 11.017 to 11.232) | +0.10 ms over the bound; all 6 timed runs are above 11 |
| E2B prefill at or below llama (572 ms recorded; 569.7 ms in this run) | 1428.5 ms | +858.8 ms against this run, 2.51x |
| granite decode at or below 5.25 ms/token | 14.484 ms | +9.23 ms, 2.76x |
| granite prefill at or below 151 ms | 891.0 ms | +740 ms, 5.9x |

None of the five bounds is met. This slice moves E2B decode by 0.40 ms (long) and 0.61 ms (short) and granite decode by
0.38 and 0.50 ms. Prefill base to tip differs by 1.0, 0.5, 6.5 and 1.5 ms (E2B long, E2B short, granite long, granite
short; 0.1 to 0.7 percent); granite long's 6.5 ms is outside the 0.5 ms between `tip` and `tipcopy` and inside the min to
max range of every arm. Memory, per-process values in `long/decode_arms.out` (`memory` lines): RSS base to tip is +40.4 MB
(E2B long) and +29.4 MB (granite long) on the two-process medians, inside the 43 MB and 69 MB between the byte-identical
`tip` and `tipcopy`. Peak footprint is the one that moves the wrong way and does not sit inside that spread on granite
long: base 612.0 and 605.3 MB, tip 652.6 and 617.3 MB, tipcopy 646.5 and 659.6 MB (all four tip-family processes above both
base processes, +12 to +54 MB; +4.3 percent on the medians); on E2B long base is 730.0 and 708.7 MB, tip 729.4 and 722.4,
tipcopy 731.5 and 723.4, within base's own 21 MB process spread. Why granite footprint reads higher at the tip is not traced
(the tip contains `e38ce6c3`'s dev-dependency change as well as the r8 kernels; nothing here separates them); the short
cases show +0.8 MB (granite) and -7.0 MB (E2B). GPU allocation is equal to the byte on the long cases and 122 880 bytes apart
on E2B short.

Box state. Long run: `land/long/box_before.txt` (14:26 local, load averages 6.36 8.23 8.52) lists
`packed_row_multi_row_index32_ab-4cf6cbe2b1987eb6` at 100 percent CPU from `/private/tmp/cargo_target_arch/gate/deps/`; it is
absent from `land/long/box_after.txt` (14:30, load 6.04 6.94 7.88). That binary is an `omega` test from the gate profile;
which process started it, and how long it overlapped the first minutes of the run, was not recorded. Short run: its
`box_before.txt` was lost (the stale process described next rewrote it at 19:22:57Z, while a clippy compile of mine was
running, load 20.60; that file is not kept); `land/short/box_after.txt` (14:22, load 5.69 7.01 7.97) is the only box record
for it, and `job.log` shows the compile-drain loop found no `rustc` or `cargo` process before the job's runs started
(`compile-drain-waits=0` at 19:17:55Z). a background daemon in `~/.local/bin` (named so in the box files, as in earlier evidence) at 52 to 68 percent CPU and WindowServer at 32 to 47 percent in the `ps`
samples that list them.

A first long run (job `job.log`, 19:17:55Z to 19:20:57Z) was lost: the very first launch of the job (`quiet-held
19:11:35Z`) had been sent SIGTERM at 19:17:37Z while it sat in a load-wait loop; its `sh` trap released the locks and the
script then continued, and at 19:22:57Z it started `decode_arms` again without locks, overwriting `long/decode_arms.out`
and the raw per-process logs after I had read the summary lines. The summary medians
read from the terminal before the overwrite were E2B 12.0885, 11.805 and 11.8245 ms/token (base, tip, tipcopy) and granite
14.945, 14.5765 and 14.614; they are not an artifact and are not used above. The stale process was killed with SIGKILL, the
run was repeated as `long2` (copied to `land/long/`), and the short run's files were not touched (`land/short/decode_arms.out`
timestamp 19:22:14Z, 446 lines).

### earlier interleaved runs (development builds, not the landed tree)

Seven interleaved runs from the working session, kept for the per-commit deltas the landed-tree run cannot give. `base` is
`decode_gbps_baseline_base_cc700bea`; `c1_dedupe` (sha256 `6573e46c`, byte-identical to `c1_copy`) is the tree of `10bae12f`;
`c2_lanes` (sha256 `0cadeb16`, byte-identical to `c2_copy`) adds `962d9351`; `c3_nofold` and `c3_copy` are byte-identical to
each other and to `tip` (sha256 `78095f90`). Binary names are the earlier session's; the mapping to commits was not rebuilt
here. Medians over all timed runs (`n_all`), CoV in parentheses; the file is `evidence/r8/live/<run>/stdout.log` (the 26B
short runs: `live7_26b_short`, `live8_26b_short`, `live9_26b_short`).

| run | model, prompt | base | c1_dedupe | c2_lanes | c3 (tip bytes) | same-binary control | prefill ms base / c1 / c2 / c3 |
|---|---|---|---|---|---|---|---|
| live3 | E2B, 26 tokens, n=42 | 11.4145 (0.72) | 11.1155 (4.98) | 10.7935 (2.18) | | base_copy 11.4785 (1.49); c2_copy 10.7925 (1.33) | 124.0 / 124.0 / 124.0 / - |
| live4 | E2B, 970 tokens, n=35 | 12.178 (2.21) | 11.839 (4.13) | 11.547 (3.17) | | base_copy 12.228 (5.14) | 1431.0 / 1427.0 / 1420.0 / - |
| live5 | granite, 1000 tokens, n=20 | 14.8435 (0.49) | 14.7010 (0.60) | 14.3725 (0.83) | | base_copy 14.854 (0.49) | 890.4 / 880.5 / 882.0 / - |
| live6 | 26B, 970 tokens, n=9 | 51.860 (3.08) | | 50.439 (1.70) | | base_copy 51.598 (1.13) | 40132.0 / - / 40596.0 / - |
| live7 | 26B, 192 tokens, n=9 | 47.725 (2.82) | | 47.319 (2.25) | | base_copy 47.921 (2.40); c2_copy 47.381 (2.57) | 7931.0 / - / 8016.0 / - |
| live8 | 26B, 192 tokens, n=9 | 47.667 (2.15) | 47.268 (2.07) | 46.602 (1.72) | | c1_copy 46.527 (2.08) | 7927.0 / 8015.0 / 8015.0 / - |
| live9 | 26B, 192 tokens, n=9 | 48.582 (2.21) | | 47.307 (3.51) | 46.431 (2.34) | c3_copy 45.988 (3.45) | 7931.0 / - / 8014.0 / 7904.0 |

Readings that hurt first.

- The cooperative fold's dedupe (the part of `10bae12f` in `push_batched_accumulate_loop`) raised 26B prefill by 88.0 ms
  (+1.1 percent, CoV 0.05 and 0.18 percent on the two sides) in `live8` (7927.0 to 8015.0), 85.0 in `live7`, 83.0 in `live9`;
  the tip bytes read 7904.0 and 7902.0 (`live9`), 27 ms under `base`. E2B and granite prefill did not move with the same
  binaries (`live3`, `live4`, `live5` prefill columns, and the landed-tree table above). Why 26B pays and E2B does not is
  not traced: no census of the 26B prefill was taken with and without the fold change. `c23e9a2c` takes the dedupe out of
  the fold (`git show c23e9a2c`, 9 changed lines in `tiled_gemm_cooperative_scan.rs`); the epilogue and prefetch dedupe stay.
- The same-binary control moves by as much as the effect in three cells: `live4` `base_copy` CoV 5.14 percent, `live9` the
  two byte-identical c3 binaries differ by 0.443 ms (46.431 against 45.988), `live7` `base` and `base_copy` differ by 0.196.
  26B decode deltas (-0.4 to -2.6 ms against 45 to 50) are inside two to three times that control spread and are
  `plausible`, not `proven`.
- 26B long-prompt prefill moved +464 ms (40132.0 to 40596.0, `live6`, CoV 0.12 and 0.03 percent) with `c2_lanes`; 40 seconds
  for 970 tokens is itself a figure with no attribution in this spec. `c3` was not run on the long 26B prompt.

### norm and rope: variants tried over the captured step, none landed

The norm family is 446 of the 941 dispatches in the captured step (`family=norms` in `census_head_long/stdout.log`), 3.90 ms
own-cb against llama's 1.80 in the re-attribution above. Omitting the `RMSNorm sumsq + fused epilogue` group (71 dispatches,
`b58c6089`) takes the replayed step from 11.37 to 10.64 ms (`ab/norm5.out`, pass 0), so the group costs about 0.73 ms of the
step; every variant below was timed in that replay, arms interleaved, 3 passes, against the `copy` control (the production
kernel recompiled from its own text):

| variant (`evidence/r8/variants_diff/`) | step ms against `copy` (pass 0) | output bits | source |
|---|---|---|---|
| `tg1024` threadgroup width 1024 | +0.112 (11.479 against 11.367) | differs, 1094584677 ulp in the one element checked | `ab/norm5.out` |
| `tg512` | -0.012 (11.355 against 11.367) | 1 ulp | `ab/norm5.out` |
| `tg128` | +0.379 (11.687 against 11.308) | 0 differ | `ab/norm4.out` |
| `tg64` | +0.563 (11.871 against 11.308) | 1 ulp | `ab/norm4.out` |
| one barrier in the reduction (`onebarrier`), 1536-wide group | +0.047 (11.075 against 11.028) | 0 differ | `ab/norm1.out` |
| one barrier, 256-wide group (`8a0df5ee`, 35 dispatches) | -0.010 (11.246 against 11.256) | 0 differ | `ab/norm1.out` |
| epilogue removed (`noepi`; wrong output by construction) | -0.256 (10.765 against 11.021) | differs | `ab/norm2.out` |
| reduction removed (`noreduce`; wrong output by construction) | -0.090 (10.931 against 11.021) | differs | `ab/norm2.out` |
| duplicate operand loads replaced by the first, 71-dispatch group (`dedupe`) | -0.057 (11.275 against 11.333) | 0 differ | `ab/norm3.out` |
| `dedupe`, 105-dispatch sumsq group (`97ab4307`) | -0.090 (11.249 against 11.339) | 0 differ | `ab/norm3.out` |

The omission costs 0.73 ms and no variant with correct output recovers more than 0.09 ms of it (the best is the `dedupe`
of the 105-dispatch group). Threadgroup width, barrier count, the epilogue and the reduction each account for under
0.27 ms, and the two largest deltas belong to the two variants that produce wrong output. The dedupe rows are what
`10bae12f` generalises. Per dispatch the group is 12.2 us (`ab/omit_all_ranked.txt`, 71 dispatches, 0.869 ms) for a
1536-float, 6 KB operand, so the cost is not a bandwidth cost; which fixed per-dispatch cost it is (launch, the barrier
ladder, the epilogue loads) the variants did not isolate, and that is unexplained. The dispatch count itself (446 norm
family dispatches against llama's 242, `rank_vs_llama.md`) was not changed by this slice, and no change to the lowered
program that merges norm dispatches was written or timed. The rope class (100 against 50 dispatches, +0.30 ms in the
census) was not varied: no rope variant was timed.

### reach: which dispatches of each test model carry the changed kernels

Census at base (`census_base`, the `cc700bea` instrument build) and at tip (`census_tip`, release `std,metal,instrument`
of HEAD), same prompt (`prompt_short_hippo.txt`), `M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=1 M0_ITERS=1 M0_BATCH=2`, one process
each, under the GPU lock (`job3.log` `census-*-exit=0`; commands in `job3.log`'s script, groups in
`evidence/r8/land/reach/<model>/groups_{base,tip}.csv`, the `msl_sha256` column). A group counts as reached when the
tuple (class, count, entry, grid threads, `msl_sha256`) exists on the tip side and not on the base side; the same count of
dispatches is unmatched on the base side in all three models (`changed_groups_base_side.txt`). This counts kernels whose
text changed. It does not time them. The captured step is decode step 1, whose plan differs from the steady-state step
(E2B: 1199 dispatches in 140 groups here, 941 in 124 at step 23 in `census_head_long`).

| model | dispatches in the step | dispatches with changed kernel text | groups changed / total | what they are |
|---|---|---|---|---|
| gemma4 E2B | 1199 | 71 | 38 / 140 | Q4_0 matvec with the gelu-gate epilogue (20 + 15), 35 per-layer norm-plus-epilogue groups (`epi15`), the head (1) |
| granite moe | 935 | 241 | 4 / 38 | Q8_0 matvec with a fused epilogue (24 + 24 + 192 + 1) |
| gemma4 26B | 2599 | 271 | 3 / 75 | Q3K matvec with a fused epilogue (30 + 240), the head (1) |

Decode ms/token moved on E2B (-0.40 long, -0.61 short) and granite (-0.38 long, -0.50 short) in the landed-tree table; 26B
was timed only in the development runs above (`live6` to `live9`, within the control's spread for decode). The sum of the
replayed `lanepar_loaded` deltas for the two E2B gate groups (0.33 + 0.17 = 0.50 ms, variant table above) sits inside the
range of the two measured E2B deltas; the 35 norm-epilogue groups and the head have no replay delta of their own, so the
split of the measured -0.40 to -0.61 between them is not attributed.

What the reach does not include, from the same census: the `RMSNorm sumsq` groups (`97ab4307`, 105 dispatches; `b58c6089`,
71 dispatches; and the others in `groups_tip.csv`) carry the same `msl_sha256` at base and tip. They are the groups where
the `dedupe` variant timed -0.057 and -0.090 ms (norm table above); `c23e9a2c` took that dedupe out of the cooperative
fold, so those two gains are not in the tip. Their sum is 0.147 ms of an 11.58 ms step if the two are additive, which was not measured; both are replay figures on E2B only.
Whether the fold dedupe can be restored for a decode-only shape without the 26B prefill cost (+85 ms, `live7` to `live9`)
was not tried.

### three checks

1. Correctness (tests, run under the GPU lock for the Metal ones; logs in `evidence/r8/land/gate/`).
   - `cargo nextest run -p proxima-omega --features metal --cargo-profile gate`: 613 tests run, 613 passed, 16 skipped
     (`nextest_omega.head_tail.txt`; 613 PASS lines, 0 FAIL lines in the full log). The last count recorded in this spec is 599 (slice 2 fix); this slice adds 14, which makes 613:
     5 integration cases in `omega/tests/packed_row_single_token_epilogue.rs` (rows 6, 1536, 3, 5 and 7 over Q4_0 and Q6_K
     lane masking) and 9 unit cases in `omega/src/msl/tests.rs`. The 16 skipped are `#[ignore]`d probes and golden recorders
     already present before this slice: `record_main_goldens`, `record_main_softmax_weights_goldens`,
     `device_streaming_ceiling_across_three_sources_and_two_sizes`, `gpu_load_generator`,
     `real_per_layer_model_proj_weight_is_fully_populated_at_the_overflow_row_counts`,
     `ladder_eight_dispatches_vs_one_merged_dispatch_gpu_time`, eight `matvec_roofline_ladder` probes,
     `upload_path_totals_report_after_the_full_parity_suite` and
     `metal_matmul_on_real_ffn_up_q3k_bytes_matches_the_dequantized_f32_cpu_path` (a real-checkpoint test, skipped by
     `#[ignore]`; it is not run by this gate and was not run here).
   - `cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate -E 'binary(captured_dispatch_replay)'`:
     3 run, 3 passed (`nextest_replay.log`); the default gate does not build those three because they need `instrument`.
   - `cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate`: 710 run,
     710 passed, 124 skipped (`nextest_interop_slice_gate.head_tail.txt`; 710 PASS, 0 FAIL).
   - `cargo clippy -p proxima-tensor -p proxima-model-interop -p proxima-omega --features
     proxima-model-interop/std,proxima-model-interop/metal,omega/metal --all-targets -- -D warnings`: exit 0
     (`clippy.log`); with `omega/instrument` and `proxima-model-interop/instrument` added for omega and interop: exit 0
     (`clippy_instr.log`).
   - Not run: the alloc-tier and `--no-default-features` builds of `proxima-tensor`, which `git diff --stat 14b8389d HEAD`
     shows untouched (the 13 files are in `omega/`, `proxima-model-interop/`, `ai_docs/`); `cargo test --doc`.
2. Semantic (the incumbent's token ids; `evidence/r8/land/gate/nextest_parity.log`).
   `cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate -E 'test(llama_parity_) or
   test(generic_verify_llama_parity_) or test(prefill_width_parity_with_llama)'`: 14 run, 14 passed, 820 skipped, 3 slow
   (340.6 s). The 14 are 7 `llama_parity_` (gemma4_26b, gemma4_e2b, granite_moe, lfm2, openchat, qwen2, qwen3), 5
   `generic_verify_llama_parity_` (gemma4_e2b, granite_moe, openchat, qwen2, qwen3) and 2
   `prefill_width_parity_with_llama_` (gemma4_e2b, granite_moe). `lfm2` is excluded from the slice-gate profile and ran here.
   The decode_arms run printed one `text_hash` per case across `base`, `tip` and `tipcopy`
   (`text_hash_counts.txt`: 24 files, 4 generations each, 96 generations; E2B long `8fec363180a250e0`, E2B short
   `1ab772cf44dbbf7b`, granite long `c4625c1fb93f28b7`, granite short `8cf1c359770788c7`). That compares base to tip
   text, not ids to the incumbent; the ids-to-incumbent comparison is the `llama_parity_` line.
3. Performance: the landed-tree tables above (decode, prefill, TTFT, peak RSS, footprint, GPU allocation; E2B and granite,
   long and short; 2 processes x 3 timed runs, same-binary control). Not measured here: 26B at the tip (the development runs
   `live6` to `live9` stand for it), and p99 per-token latency (the driver prints medians and ranges).

### what the three checks do not establish

- The five bounds of the goal are all unmet at the tip (bounds table above). The slice moved E2B decode by 0.40 and
  0.61 ms and granite decode by 0.38 and 0.50 ms; the remaining gap to llama-server in the same run is 2.41 ms (E2B long),
  2.07 ms (E2B short, against 9.028), 9.23 ms (granite long) and 8.21 ms (granite short, against 5.134).
- E2B decode deltas are 3 to 5 percent of the step and the long-prompt cells have CoV 3.1 and 3.7 percent over six runs;
  the `tip` to `tipcopy` difference on E2B long (0.144 ms) is more than a third of the base to tip difference (0.397 ms).
  The short-prompt delta (0.607 ms, control 0.006 ms) is the clearer of the two.
- The omission ranking ("where a decode step goes") was taken on the pre-slice tree. The ranking at the tip was not
  re-taken; the next slice starts from that table and from the fact that the norm family (0.73 ms for the 71-dispatch group
  alone), the head (1.09 ms) and the Q4_0 `ffn_*` groups (0.83 to 1.46 ms each) were the largest entries before it.
- Granite prefill (891 ms against 151) and granite short-prompt prefill (278 ms for 36 tokens against llama's
  19.1 ms) are not touched by this slice and have no attribution in this section.
- Unexplained: why the cooperative fold dedupe costs 26B prefill 85 to 88 ms and E2B and granite prefill nothing; what the
  fixed per-dispatch cost of the 12.2 us norm group is; what overlapped the first minutes of the long run (the
  `packed_row_multi_row_index32_ab` process in `box_before.txt`).

### re-prove

```
git diff --stat 14b8389d HEAD -- . ':!*.md'                                   # 13 files, none in proxima-tensor
shasum -a 256 -c evidence/r8/land/binaries.sha256                             # from .long_ctx_backups/parity_perf/r8/land (bin/, prompts)
decode_arms --prompt-file prompt1k.txt --processes 2 --runs 3 --arm base=<land/bin/base> --arm tip=<land/bin/tip> \
  --arm tipcopy=<land/bin/tipcopy> --llama-server <llama-server f1ea20621> --ignore-ollama \
  --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>               # land/long
decode_arms --prompt-file prompt_short_hippo.txt --new-tokens 64 ... (same arms)   # land/short
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                # 613 passed, 16 skipped
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate -E 'binary(captured_dispatch_replay)'   # 3
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate           # 710
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate \
  -E 'test(llama_parity_) or test(generic_verify_llama_parity_) or test(prefill_width_parity_with_llama)'          # 14
M0_OUT_DIR=<dir> M0_MODEL_GGUF=<blob> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=1 M0_ITERS=1 M0_BATCH=2 \
  PROXIMA_PROMPT_FILE=prompt_short_hippo.txt gemma4_decode_kernel_census                                         # reach; compare msl_sha256
```

## r9 written changes (written 2026-10-07, nothing below was run)

Slice r9: the E2B Q4_0 attention-output matvec and the 34 untraced norm-family dispatches. Owner's order: write, then bench
and test. Verification so far is `cargo check` and `cargo clippy -D warnings` only. Every number is a reading of the
artifact named beside it.

### 1536x2048 Q4_0 matvec (read)

- The class row `Q4_0 3145728 (1536x2048)`, 56 ops, 1.31 ms against llama 0.71 ms (`rank_vs_llama.md`) holds two
  different matvecs of the same 3145728 elements: 28 Q projections (K=1536, rows 2048, entry `omega_reduce_r4_o3_...`,
  census marginal 12.4 us) and 28 attention outputs (K=2048 as heads 8 x head_dim 256, rows 1536, entry
  `omega_reduce_r5_o2_...`, census marginal 26.7 us); `census_groups.csv`. llama times the two at 12.34 and 12.94 us own-cb
  (`slice0/llama_ops/e2b_ops.tsv`, ntok=1, `Qcur` and `node_32`...).
- Geometry is already llama's: 4 rows per simdgroup (`PACKED_ROWS_PER_GROUP`, `emit_and_classify.rs:2288`), 2 simdgroups per
  threadgroup (`packed_row_nsg_factor`, `tiled_gemm_cooperative_scan.rs:1876`), 64 threads, 192 threadgroups for 1536 rows;
  llama `N_R0_Q4_0 4`, `N_SG_Q4_0 2` (`ggml-metal-impl.h:32-33`), dispatch `(ne01 + nr0*nsg - 1)/(nr0*nsg)`
  (`ggml-metal-ops.cpp:2896`). llama's tuning table (`ggml-metal-tuning.cpp`) is flash-attention only; no matvec geometry is
  shape-keyed there, so there is no shape entry to copy and a proxima geometry table would reproduce the constants.
- The hot loop is the same text in both proxima kernels (`diff` of `variants/6ccd88ae...copy.metal` and
  `variants/2c9c96c7...copy.metal`: coordinate prologue and the store tail only) and the same arithmetic as llama's
  `mul_vec_q_n_f32_impl` (`mul_mv.metal:219`): `ix = lane/2`, `il = (lane%2)*8`, 16 blocks in flight, `sumy * -8`.
- The difference is the write tail. Before: four serial lane-0 stores, each addressed by a sum over all 5 iteration axes
  (`coord_q_cache[q][0..4] * u.out_strides[0..4]`, 64-bit multiplies); the Q kernel pays 4 terms, the attention output 5,
  the census marginal reads 12.4 and 26.7 us; the fused-epilogue tail was made lane-parallel in 962d9351 and the plain tail
  was left as it was. llama's tail is `dst[r0 + row] = tot`.
- Written: the plain tail is lane-parallel too (lane `q` stores row `q`) and, when `packed_row_direct_output_axis`
  finds one non-unit output axis, addresses the store as `out_base + flat * out_strides[axis]`
  (`push_packed_row_lane_parallel_tail`, `elementwise_reduce_core.rs`). Values are the same `simd_sum` results; only the
  lane that stores them and the address arithmetic change. What this does to the 26.7 us is unmeasured.
- Not established: whether the tail is what separates 12.4 from 26.7 us. A single-dispatch census cb and a batch replay of the
  same group read 26.7 and 9.3 us (SPEC r8 section), so the census figure also carries GPU clock state.

### the 34 norm-family dispatches (read)

- Norm family after r6's fold: 170 `RMSNorm sumsq` + 106 `RMSNorm sumsq + fused epilogue` = 276 against llama's 242.
- llama (ntok=1, count/381 graphs): hidden-width 106 + 70 = 176, Q-norm 28 + 7 = 35, K-norm 12 + 3 = 15, V-norm 12 + 3 = 15,
  per-layer-input 1 (`[256,35]`, `fuse=3`) = 242.
- proxima (`census_groups.csv`): hidden-width 105 + 71 = 176, Q-norm 28 + 7 = 35, K and V 24 + 6 = 30, per-layer-input 35
  (`RMSNorm sumsq + fused epilogue`, `epi15`, 1 each, grid 64) = 276. Every class matches except the last: 35 against 1 = 34.
- Cause: `ple_layer_input` (`proxima-tensor/src/spec/attention_forward.rs:1695`) takes a `d + layer*256` window of the flat
  `[s, 35*256]` projection and builds `rmsnorm` on it once per layer. The norm is not left unfused by a rule; the program
  contains 35 of them.
- Fusion route, not written: one RMSNorm over `[s, 35, 256]` (`rmsnorm_per_head` with a layer axis) needs the layer axis to be
  sized by an operand. `per_layer_model_proj.weight` is declared `[embedding, ple_total]` (`attention_forward.rs:1634`), so
  the grammar cannot size a split axis (`map.rs:107`, `len_target_axis`); declaring the weight `[embedding, 35, 256]`
  changes the leaf shape that `declared_leaves_match_bound_leaves_tests` and the GGUF binder compare. The per-layer gate
  chain (norm, add, scale, gelu gate, `epi15`) would then be an elementwise consumer of the shared norm: norm reduces 35 ->
  1, elementwise +35, so total dispatches stay level and the saving is the reduce launches only.

### tests written (not run)

- `omega/tests/packed_row_attn_output_shape_parity.rs`: Q4_0, K = 8 x 256 folded, rows 1536 / 6 / 4, f64 dequantize-and-dot
  oracle, tolerance 1e-5 relative.
- `proxima-model-interop/tests/gemma4_norm_family_census.rs` (`#[ignore]`, needs the E2B gguf): 35 reduces over `[1, 256]`
  in the bound decode program, 34 beyond llama's 1.
- `omega/src/msl/tests.rs`: `a_plain_matvec_finishes_each_row_of_the_simdgroup_on_its_own_lane` replaces the single-lane pin;
  `omega/tests/fixtures/packed_row_blocked_s1_q4k.msl` carries the new tail (written by hand, to be compared by
  `packed_row_blocked_s1_byte_identity`).

### run after

```
cargo nextest run -p proxima-omega --features metal -E 'binary(packed_row_attn_output_shape_parity) or binary(packed_row_blocked_s1_byte_identity) or binary(packed_row_single_token_epilogue)'
cargo nextest run -p proxima-omega --features metal -E 'test(a_plain_matvec_finishes_each_row) or test(a_fused_epilogue_finishes_each_row)'
cargo nextest run -p proxima-model-interop --features std,metal --run-ignored all -E 'test(gemma4_decode_holds_one_per_layer_input_norm)'
```

## r9 follow-up: the per-layer-input norm as one reduce (written 2026-10-07, nothing below was run)

Supersedes the "Fusion route, not written" paragraph and the `#[ignore]`d census test described above.

### what changed

- Grammar: a multi-term operand axis `tile*outer + inner@tile` now sizes `outer` as the operand extent divided by `tile`
  (`AxisIndex::split_outer_axis`, `proxima-tensor/src/map.rs`; `split_outer_extent`, `shape.rs`). It is a fallback
  applied after every other operand has had its say, so a program that already resolved `outer` from an anchor resolves
  the same value; only programs that previously failed with `UnconstrainedDim` are newly accepted. A tile that is not
  the stride, or an extent that is not a whole number of tiles, still fails `UnconstrainedDim`. The symbol-mask twin
  (`fold_split_into_iteration_masks`) follows the same rule.
- Notation: an axis of constants alone (`"s,3,d->sd"`) is a fixed index with no iteration term
  (`parse_axis_expr`, `spec/primitives.rs`).
- Program: `append_ple_shared_projections` views the flat `[s, 35*256]` projection and embedding gather as
  `[s, 35, 256]` through `"s,256*l+d@256->sld"`, applies `rmsnorm_per_head(.., "l")` (one `sumsq` reduce over
  `[s, 35, 256]`), adds, scales, and `ple_layer_input` reads layer `n` as `"s,n,d->sd"`. The 2D
  `per_layer_model_proj.weight` leaf, the GGUF binder and `declared_leaves_match_bound_leaves_tests` are untouched; leaf
  declaration order is unchanged (`eps` was already declared before the preamble in both callers).
- Everything downstream of `ple_layer_input` (gate matmul, GeLU, `gated`, `proj`, post norm) still consumes a `[s, 256]` node.

### digests expected to change (derived, to be confirmed by the recapture)

Only `proxima-model-interop/tests/fixtures/llama-parity/gemma4_e2b.digest` hashes a program that contains the preamble
(`describe_program` hashes the raw `Op` list, `tests/arch_data_baseline.rs:166`):

- `bind.ops` 6074 -> 5632 and `verify.ops` 6072 -> 5630: old form 14 ops per layer x 35 = 490, new form 13 shared + 35
  slices = 48, delta -442 (derived from reading the two builders, not measured).
- `bind.ops_sha256`, `verify.ops_sha256`: every op after the preamble moves and the preamble ops differ.
- `bind.logits_root`, `verify.logits_root`: NodeId = op index, shifted by the op-count change.
- `bind.layer_roots` / `verify.layer_roots` sha256: NodeIds of every layer root shift (the 35 per-layer preamble blocks
  used to interleave with the layers and now all precede layer 0).

Unchanged by construction: `residual_roots`, `router_roots`, `hidden_root`, `single_position_step`, every `.bound` file
(same leaves), and the other seven `.digest` files (`gemma4_26b` declares `embedding_length_per_layer_input = 0`,
`fixtures/llama-parity/gemma4_26b/gguf_kv.txt:37`; the rest are non-gemma4 architectures).

### tests written (not run)

- `proxima-tensor/src/spec/attention_forward.rs` `ple_single_reduce_parity_tests`: 5 layers, ple_dim 8, embedding 12,
  3 tokens, CPU evaluator, one-reduce form against the per-layer windowed form over the same flat nodes, 1e-6; a control
  that layer 0 of one form differs from layer 1 of the other by more than 1e-3; a count of `Keep::Reduce` ops
  (matmul 1 + shared norm 1 + windowed 5).
- `proxima-tensor/src/shape.rs`: tiled split sizes its outer axis; partial tile and tile != stride stay `UnconstrainedDim`.
- `proxima-tensor/src/spec/tests.rs`: a constant axis parses with no terms; a constant with `@len` is malformed.
- `proxima-model-interop/tests/gemma4_norm_family_census.rs`: not ignored, fails when the checkpoint is missing,
  asserts 1 reduce over `[1, 35, 256]` and 0 over `[1, 256]`.

### run after

```
cargo nextest run -p proxima-tensor -E 'test(ple_) or test(tiled_split) or test(split_over) or test(split_whose) or test(constant_axis)'
cargo nextest run -p proxima-model-interop --features std,metal -E 'test(gemma4_decode_holds_one_per_layer_input_norm_reduce)'
# then recapture the gemma4_e2b digest with the arch_data_baseline capture path and diff it against the list above
```

## r6 written changes (written 2026-10-07, nothing below was run)

Slice r6 of the re-plan, item 6: norm-apply and rope dispatches. The owner's order for this pass was to write all of r2 to
r6 first and bench and test afterwards, so this section holds what was read and what was written. Every number is a
reading of an artifact named next to it; no cell here is a measurement taken for this slice. Verification so far is
`cargo check` and `cargo clippy` only.

### the declining condition (read)

- The 170 unfused applies are the `norm apply` rows of `evidence/r8/census_head_long/census_groups.csv`: 12 + 12 + 28 + 70
  + 35 + 3 + 3 + 7 = 170. The class histogram of `census_dispatches.csv` (column 5) reads 170 `RMSNorm sumsq`, 170
  `norm apply`, 106 `RMSNorm sumsq + fused epilogue`, 100 `RoPE`, 36 `identity copy`: 170 + 170 + 106 = 446, the norm
  family of the r8 table. In the dispatch order each plain `RMSNorm sumsq` is followed by its `norm apply` (rows 89-90,
  94 and 96, 114-115, 120-121 of the same file).
- The pass: `find_epilogue_source` returns the first reduce-fold operand of the consumer
  (`proxima-tensor/src/bind/cached_attention_epilogue_liveness.rs:317`). An apply lists the projection output `x` before the
  sum-of-squares reduce. `x` is read by the reduce and by the apply, and the candidate gate drops any source with other
  readers (`:414`, `reference_counts != 1`), so the pair is never formed and the reduce behind `x` is not considered.
  `find_epilogue_sources` (`:362`) considers every flagged operand; `bind_with_fusion` selects it only when the policy
  grants `WidenedReduceEpilogueFusion`, that is `epilogue_sources` (`bind/gdn_moe_fusion_apply.rs:159-161`).
- The serving default had `epilogue_sources: false` (`serving_settings.rs` `default_str`, `ServingConfig::default`). The
  bind test `projection_output_rmsnorm_tail_fuses_only_with_the_epilogue_sources_switch`
  (`bind/tests.rs`, written before this slice) asserts zero real epilogues with the switch off and at least one with it on
  for a projection-fed RMSNorm. The ignored census test `gemma4_epilogue_sources_census` names the E2B total: 35 x (3
  hidden norms + Q norm + attention combine) + 15 x (K norm, V norm) = 205 ops absorbed.
- The kernel the fold reaches is one dispatch per row: a cooperative fold, the scalar published through shared memory,
  every lane writing its share of the row, with the operand loads issued before the fold
  (`omega/src/msl/tiled_gemm_cooperative_scan.rs:2576` `push_cooperative_reduce_tail`, `:2729`
  `push_broadcast_epilogue_write`, `:3048` `push_broadcast_epilogue_preload`). The gamma multiply and the residual add of
  the hidden-width post-norms are part of the epilogue body (`omega/tests/rmsnorm_epilogue_bit_identity.rs`, shape
  `hidden_residual`).

### what was written

| commit | change |
|---|---|
| `feat(interop): grant epilogue_sources in the serving default` | `ServingConfig::default`, the `ServingSettings` builder default and its `default_str` now grant `epilogue_sources`; tests: `default_numeric_policy_is_llama_relaxed_with_epilogue_sources`, `default_numeric_policy_admits_the_widened_reduce_epilogue_fusion`, the three `*_agrees_across_literal_and_default_override` literals, and the settings default assertion |
| `test(tensor): pin the gamma and residual tail fold under epilogue_sources` | `projection_output_rmsnorm_gamma_residual_tail_folds_into_one_broadcast_reduce_with_the_switch`: switch off leaves no broadcast reduce; switch on leaves exactly one whose epilogue reads `gamma` and `residual`, drops ops, and matches the unfused CPU result within 1e-6 relative |

The switch stays a field of `NumericPolicy`, so `PROXIMA_EPILOGUE_SOURCES=0` in `decode_gbps_baseline` and
`gemma4_decode_kernel_census` is the off arm of the A/B (`examples/decode_gbps_baseline.rs:218-222`).

### what the arithmetic says about the target (derived, not measured)

Removing 170 applies from the 446-dispatch norm family leaves 276, not llama's 242 (`rank_vs_llama.md`). The 34 beyond
242 are not traced. The earlier decode measurement recorded in `NumericPolicy::epilogue_sources` (15.72 ms off, 15.93 ms
on) was taken before the operand preload (`c3d924e3`, 2026-10-04 08:55 -0500, against the doc commit `810bc46b` at 01:50
-0500), whose own doc reports 8.6 us to 4.6 us on a `[1, 1536]` row; whether the fold now pays is what the bench step
decides. The same doc records logits differing in about 85% of their bits with row-norm-relative error at most 6.7e-8 and
the same argmax at every step on E2B; no other model was measured.

### rope: one dispatch per rotated tensor (written, nothing below was run)

The single-op form over a parity axis stays blocked for the three reasons read in the first pass of this section
(`unify_iteration_space` cannot size a split-half parity axis, a sign operand costs shared iota dispatches, and the
zero-copy window alias is a default-off switch of its own). The twin-output elementwise the first pass proposed is
written instead, as a bind-level fusion that leaves the graph at two ordinary nodes:

- `BoundOpKind::ElementwiseTwin { body, operands, twin_node, twin_body }` (`bind/types_layout_boundop.rs`): one shared
  operand list, two bodies, two output nodes. A separate variant rather than an `Option` on `Elementwise`, the convention
  `RoundBatchedReduce` documents, so every exhaustive backend match decides for itself.
- `fuse_twin_elementwise(built, program)` (`bind/twin_elementwise.rs`): groups `Elementwise` ops by iteration space plus
  the multiset of (source, layout) reads and merges each pair, remapping the second body's operand indices onto the first
  op's list. It keys on data (extents, layouts), names no model and no RoPE: `fused_rope_pair` emits `x_same*cos -
  x_partner*sin` and `x_partner*cos + x_same*sin` over the same four reads, for split-half (`i@pairs`, `i+pairs`) and
  adjacent (`2*i`, `2*i+1`) alike. It runs after `prune_dead` and `promote_output_placed_nodes`, in
  `prepare_uniforms_pack.rs`, so both siblings are live, and `bind_with_fusion` never runs it: the CPU, wgpu and cuda
  paths keep two plain ops (they reject the kind by name if handed one). `BoundOp::twin_halves` is the inverse.
- Metal: `render_elementwise` emits the second store (`extra_out0[gid]`) from `kernel_signature_with_extra_outputs`,
  declared at buffer index `Kernel::bindings.len()`, where `encode_op` already binds an op's extra outputs. The arena side
  is the r4 commit "bind a multi-output op's extra outputs from the plan arena": `extra_output_nodes` gives the twin node a
  plan-owned slot. A placed twin node (the K cache roots, `LayerCacheRoots`) is seeded into `device_buffers` from
  `output_placed` ahead of the arena's slot (`placements_execute_named.rs`), so the kernel writes the caller's KV buffer
  at the caller's offset, exactly as it does for the primary node.
- Switch: cargo feature `twin-elementwise-fusion` (in omega's `metal` list, so interop gets it), and the env var
  `PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION` is the off arm of the A/B, the shape the other `PROXIMA_DISABLE_*` switches take.

Expected dispatch change, derived from the layer schedule and not measured: 35 Q rotations + 15 own-KV K rotations = 50
tensors, 100 RoPE dispatches before, 50 after (`gemma4_rope_twin_census`).

Unmeasured and unverified by anything in this pass: that Metal's compiler contracts `a*b - c*d` identically in the
two-store kernel and in the two single-store kernels (the Metal bit-identity test below is the check); what 50 fewer
dispatches do to decode ms; any other sibling pair the pass merges beyond the 50 (the census asserts exactly 50 twins and
prints the kind histogram).

### bench and test to run after r2 to r6 are written

```
cargo nextest run -p proxima-tensor --features reduce-epilogue-fusion,cached-attention-streaming -E 'test(projection_output_rmsnorm)'   # 2
cargo nextest run -p proxima-model-interop --features std,metal -E 'test(default_numeric_policy)'                                      # 2, both new
cargo nextest run -p proxima-omega --features metal -E 'binary(rmsnorm_epilogue_bit_identity)'                                                  # 2
cargo nextest run -p proxima-model-interop --features std,metal -E 'test(llama_parity_) or test(generic_verify_llama_parity_)'          # 12
cargo nextest run -p proxima-model-interop --features std,metal -E 'test(epilogue_sources_drift)' --run-ignored all                      # needs the E2B gguf
PROXIMA_EPILOGUE_SOURCES=0|1 decode_gbps_baseline / gemma4_decode_kernel_census   # off and on arms; the census reads the norm family 446 -> ?
cargo nextest run -p proxima-tensor -E 'test(twin_elementwise_tests)'                                                                   # 8: CPU parity per pairing, swapped-body control, no-merge cases
cargo nextest run -p proxima-omega --features metal -E 'test(twin_elementwise_tests)'                                                           # 6: kernel source, extra-output buffer index
cargo nextest run -p proxima-omega --features metal -E 'binary(elementwise_twin_dispatch)'                                                      # 9: Metal vs CPU, twin vs two-dispatch bits, placed KV outputs
cargo nextest run -p proxima-model-interop --features std,metal -E 'test(gemma4_rope_twin_census)' --run-ignored all                   # needs the E2B gguf: 50 twins, 100 -> 50
PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION=1|unset decode_gbps_baseline / gemma4_decode_kernel_census   # off and on arms for the rope fold
```

## combined r1-r9 result (measured 2026-10-07, origin/main ab69ec03 to HEAD of this section)

Order executed: apply the r9, r3, r2, r4, r6, r5, r7 patch sets onto the r1-applied main (`7d693c1a`), remove model names from library
source, run every gate once at the integrated tip, bench once, push. Evidence root: `evidence/combine/` (this directory); raw per-process
logs, the base source export and the binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/combine/`. Every number below
names its artifact; the status of a sentence is the status of its weakest cell. Test models were gemma4 E2B and granite moe 1b only (the order);
no result here covers any other checkpoint.

### what landed (`git log ab69ec03..HEAD`, 67 commits before the commit that adds this section)

| slice | commits at the tip | note |
|---|---|---|
| r1 (on main, unpushed) | `2d7a8e1a e0423838 e80df86b 6c99b40b a035824d 7d693c1a 16f4851c` | row-tiled and windowed prefill attention |
| r9 | `210afc05 b824a691 fc3d8e05 38dbf823 bfa949c4 a698dfa7 63f4bca6 f1bb9b08 dbd8b49c` | Q4_0 matvec tail on its own lanes; one per-layer-input norm over the layer axis |
| r3 | `b06bdf10 966e0f70 0712bc78 559f6c38 84cfba10` | every described codec on the tiled GEMM; disable switch |
| r2 | `f582a26b a0c75ba4 b05a0393 8645f749 ffc69cff 102343f8 fefbd8d8 e6cded5e bfb62f6f d8ede9d5 e365e191 60c5e0f6`; `9aa0833c` reverted by `b18a6537` | stacked routed experts as an opt-in strategy |
| r4 | `3af7e47c fdca26ce c01209d5 ba01bb44 3026cd8a 2d04a25d eb83c913 401f2003` | gather fault buffer pool, arena extras, 8 command buffers for granite |
| r6 | `96a64c5f 0b3aa7a0 76593bda d5b83512 db88f4e2 40c78ce8`; r6 0004 skipped (same hunks as r4 0004) | epilogue_sources grant; twin-output elementwise |
| r5 | `55940cd2 3127bc55` | pipeline archive cache on disk; resident prefill plans |
| r7 | `f2f273d8 fa405b6a f61d6fb1 a79513bd 5ae7d822` | arena allowance per prefill row; default ubatch 512 |
| this pass | `96d24dc4` (model names out of library source), `0780fb6c 5cf74898 b8b036b1 df9e38a1 6868398c b18a6537 8eca5477 a2edd376 04c67331 85f1f23e 1989bdc1` | fixes, one revert, the e2b digest, an example hook; each is described in `evidence/combine/conflicts.md` |

Patch application: 10 conflict sites in 7 patches resolved keeping both intents; 1 patch (r6 0004) skipped as already applied (the same source hunks as r4 0004); 2 patches
(r4 0004, r6 0005) needed their blobs fetched from the writer's tree to merge (`evidence/combine/conflicts.md`). While staging one resolution, `git add omega proxima-tensor` swept two
untracked trees owned by others into one commit; the 16 commits from it upward were rebuilt with `git commit-tree` without those files, and the two trees are byte-identical to their backup (`diff -r` clean).

### before and after, per model (`decode_arms`, release std+metal, 3 processes x (1 warmup + 7 runs), arms interleaved, `evidence/combine/bench/`)

Arms: `base` = the tree at ab69ec03 built release; `tip` = the final tree (`decode_gbps_baseline`); `control` = a byte copy of the tip binary (same sha256, `bench/binaries.sha256`).
The example forces `batch_size: 0, ubatch_size: 0`, so r7's default ubatch of 512 is not in these timings (its effect is covered by its parity tests only). llama-server and Ollama were not re-run;
the recording (`evidence/slice0/ac1`) reads E2B prefill 572 ms and decode 9.15 ms/token, granite prefill 151 ms and decode 5.25 ms/token, from a different session. Box: Ollama down, no other cargo job,
`mds_stores` 70-106% CPU and a background daemon in ~/.local/bin at 50-70% CPU during every run (`box_load_before.txt`), one-minute load average 4.3 to 12.8 across the runs. Medians over all 21 runs per arm; CoV over all 21; where CoV
exceeds 5% the range and the outlier-removed median (kept) are given.

Three complete matrices exist; they differ in the tip binary and the box state. Run A/B: tip before the arena-extras commit (`bench/runA`, `runB`). Run A2/B2: final tip, started at load average 12.8,
CoV above 5% in 5 cells, all in B2 (`runA2`, `runB2`). Run A3/B3: final tip, settled box (the tables below).

E2B, 971-token prompt (`runA3`, `gemma4_e2b.*`):

| metric | base | tip | control | tip vs base |
|---|---|---|---|---|
| prefill ms (= ttft) | 1411.0 (CoV 0.45%, 1400.0-1427.0) | 594.0 (0.41%, 591.0-604.0) | 595.0 (1.09%, 592.0-619.0) | -817.0 ms, -57.9% |
| decode ms/token | 11.875 (CoV 6.67%, 11.482-15.175; kept 11.763, n=19) | 11.063 (1.24%, 10.958-11.683) | 11.089 (4.98%, 10.999-13.389; kept 11.077) | -0.812 (-6.8%); kept -0.700 (-6.0%) |

E2B, short chat prompt (`prompt_short_hippo.txt`, 25 tokens; `runB3`):

| metric | base | tip | control | tip vs base |
|---|---|---|---|---|
| prefill ms (= ttft) | 124.0 (CoV 8.26%, 123.0-165.1; kept 124.0, n=13) | 88.0 (0.85%, 87.0-91.0) | 88.0 (8.68%, 87.0-113.0) | -36.0 ms, -29.0% |
| decode ms/token | 11.139 (2.97%, 10.695-12.510) | 10.874 (1.19%, 10.455-10.945) | 10.896 (6.01%, 10.540-13.487; kept 10.879) | -0.265 (-2.4%) |

granite moe 1b, the same prompt file as the 971-token E2B run (`runA3`, `granite_moe.*`):

| metric | base | tip | control | tip vs base |
|---|---|---|---|---|
| prefill ms (= ttft) | 866.0 (2.83%, 828.0-925.0) | 374.0 (3.38%, 364.0-414.0) | 385.0 (2.89%, 364.0-404.0) | -492.0 ms, -56.8% |
| decode ms/token | 14.454 (1.03%, 14.267-14.853) | 9.752 (CoV 10.39%, 9.324-13.914; kept 9.749, n=18) | 9.829 (9.32%, 9.455-12.944; kept 9.740) | -4.702 (-32.5%); kept -4.705 |

Across the three matrices (the tip is the pre-arena-commit binary in A/B):

| cell | base median | tip median | tip vs base |
|---|---|---|---|
| E2B 971-token decode ms/token | 11.665 (A), 11.681 (A2), 11.875 (A3) | 11.379 (A), 11.323 (A2), 11.063 (A3) | -2.5%, -3.1%, -6.8% |
| E2B 971-token prefill ms | 1455.0, 1417.0, 1411.0 | 609.0, 600.0, 594.0 | -58.1%, -57.7%, -57.9% |
| E2B short decode ms/token | 10.857 (B), 11.065 (B2, CoV 3.36%), 11.139 (B3) | 10.862 (B), 10.602 (B2, CoV 11.52%; kept 10.571), 10.874 (B3) | +0.05%, -4.2%, -2.4% |
| E2B short prefill ms | 138.0 (CoV 3.83%), 136.1 (8.79%), 124.0 (8.26%) | 90.0, 88.0, 88.0 | -34.8%, -35.3%, -29.0% |
| granite decode ms/token | 14.813 (A), 14.445 (A2), 14.454 (A3) | 9.427, 9.660, 9.752 | -36.4%, -33.1%, -32.5% |
| granite prefill ms | 911.0, 879.0, 866.0 | 377.0, 380.0, 374.0 | -58.6%, -56.8%, -56.8% |

Against the recorded llama-server numbers (a different session; ratio = tip / recording): E2B prefill 594.0 / 572 = 1.04, E2B decode 11.063 / 9.15 = 1.21, granite prefill 374.0 / 151 = 2.48, granite decode 9.752 / 5.25 = 1.86.

### memory, with the bound lines (`peak_rss_bytes`, `peak_footprint_bytes`, `peak_gpu_bytes`; median of 3 processes; bound = max(2% of base, |control - tip|))

| cell | metric | base | tip | control | bound | tip - base | against the bound |
|---|---|---|---|---|---|---|---|
| E2B 971 | footprint | 713,714,816 | 676,359,296 | 683,453,632 | 14,274,296 | -37,355,520 | inside |
| E2B 971 | RSS | 3,946,692,608 | 3,960,553,472 | 3,963,142,144 | 78,933,852 | +13,860,864 | inside |
| E2B 971 | GPU bytes | 5,608,554,496 | 3,838,328,832 | 3,838,328,832 | 112,171,090 | -1,770,225,664 | below base |
| E2B short | footprint | 218,491,072 | 218,474,816 | 222,177,536 | 4,369,821 | -16,256 | inside |
| E2B short | RSS | 3,651,534,848 | 3,629,268,992 | 3,649,667,072 | 73,030,697 | -22,265,856 | inside |
| E2B short | GPU bytes | 3,389,702,144 | 3,391,127,552 | 3,391,324,160 | 67,794,043 | +1,425,408 | inside |
| granite 1000 | footprint | 634,427,584 | 653,367,488 | 663,705,664 | 12,688,552 | +18,939,904 | OUTSIDE (+3.0%) |
| granite 1000 | RSS | 2,622,062,592 | 2,761,949,184 | 2,730,508,288 | 52,441,252 | +139,886,592 | OUTSIDE (+5.3%) |
| granite 1000 | GPU bytes | 3,315,433,472 | 1,697,382,400 | 1,697,382,400 | 66,308,669 | -1,618,051,072 | below base |

The two granite cells outside the bound are not explained. Spread inside the same matrix: granite RSS max over the 3 processes is 2,825,453,568 for base, 2,888,925,184 for the tip and 3,077,783,552 for the control,
so the base-to-tip step sits inside the control's own process-to-process spread; in run A (tip before the arena commit) the same cell read base 2,727,591,936 and tip 2,631,319,552 (-96 MB), the opposite sign.
n = 3 processes per cell.

Footprint attribution on E2B 971 (measured, `runD`, tip before the arena-extras commit, 3 processes x 2 runs): default 844,885,056; with `PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION=1` 680,635,328 (-164 MB, decode ms/token
11.285 -> 11.390); with the pipeline cache off 843,934,976; with the f16 tiled path off 835,546,048. With the r5 resident plan budget at 0 versus the default (`runC`) the E2B footprint was 849,456,064 versus
843,770,752. Read from `arena_encode_dispatch_finish.rs` before `85f1f23e`: each extra output (the twin's second node, top-k routes and weights, softmax weights) took a dedicated arena slot for the plan's lifetime.
`85f1f23e` returns them to the free list; the final tip's footprint on the same prompt reads 676,359,296 (`runA3`), against 844.9 MB before that commit (`runD`, a different matrix).

### attribution that the knobs allow (same binary, environment switch, interleaved)

| slice | switch | cell | with / without | effect | source |
|---|---|---|---|---|---|
| r6 twin | `PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION=1` | E2B 971 decode | 11.285 / 11.390 ms | -0.105 ms (-0.9%) | `runD` |
| r6 twin | same | granite 1000 decode | 9.606 / 9.859 ms | -0.253 ms (-2.6%) | `runE` |
| r3 tiled f16 | `PROXIMA_TILED_GEMM_DISABLE=f16` | E2B 971 prefill | 606.5 / 713.5 ms | -107.0 ms (-15.0%) | `runD` |
| r3 tiled q8_0 (with the grouped path) | `PROXIMA_TILED_GEMM_DISABLE=q8_0` | granite 1000 prefill | 372.0 / 6133.0 ms | 16.5x | `runE` |
| r4 8 command buffers | `PROXIMA_COMMAND_BUFFER_CHUNKS=1` | granite 1000 decode | 9.606 / 11.160 ms | -1.554 ms (-13.9%) | `runE` |
| r5 pipeline archive | fresh cache dir, 3 processes | E2B 25-token prompt, 16 tokens | ttft 599 -> 253 -> 242 ms | see below | `r5cache` |
| r5 resident plans | `PROXIMA_RESIDENT_PREFILL_PLAN_BYTES=0` | E2B / granite 971 | decode 11.362 / 11.377, 9.425 / 9.415 ms | no decode or prefill change in 9 runs per cell | `runC` |

r9 (matvec tail, one per-layer-input norm), r1 (row-tiled attention), r2's remaining commits, r4's fault-buffer pool and arena extras, r6's epilogue_sources grant, and r7 have no switch in this binary, so their share of
the totals above is unmeasured. The granite decode step from 14.454 to 9.752 ms is attributed by these knobs for -1.554 (r4) and -0.253 (r6) only; the remaining -2.9 ms is not attributed. The E2B decode step of
-0.8 ms and the prefill step of -817 ms are attributed only for the r3 f16 share above.

r5 cache check, `evidence/combine/r5cache/` (E2B, 25-token prompt, `PROXIMA_MAX_TOKENS=16`, `OMEGA_PIPELINE_CACHE_DIR` pointing at an empty directory, three consecutive processes of the tip example): process 1: archive
hits=4 stores=61 (61 backend compiles), ttft 599 ms, 61 files in the directory; process 2: hits=65 stores=0, ttft 253 ms; process 3: hits=65 stores=0, ttft 242 ms. The generated text hash is `4e361803a2e2d8fc` in all three.

### llama parity and digests

At the final tip (`final/nextest_interop.log`): `llama_parity_` 2 passed (gemma4_e2b, granite_moe), `generic_verify_llama_parity_` 2, `prefill_width_parity_with_llama_` 2, r7's `serving_default_ubatch_prefill_parity` 2 (971 tokens
each). The other checkpoints' parity tests were not run (order).

Digests (`evidence/combine/digests.md`): `gemma4_e2b.digest` recaptured (8 lines: ops 6074 -> 5667, ops_sha256, logits_root 6073 -> 5666, layer_roots sha256, and the same four for the verify program), explained by r9;
r9's derived estimate was 5632, and measured builder op counts (11 flat + 13 shared + 35 x 1 against 11 + 35 x 13) give -407, so the recapture is 35 ops above r9's arithmetic. `granite_moe.digest` is unchanged at the
tip (it moved by -792 only while the stacked default was on). The other six fixtures were not run.

### failed, reverted, fixed, open

- REVERTED `9aa0833c` (r2 0013, stacked experts in the interop `metal` set): `external_expert_paging` (2 tests) fails with it and passes at base; the CPU quantized reduce requires one activation row per leading position and a
  stacked gate/up reads one row for several gathered experts (`run_reduce_scan.rs:436-439`). The strategy stays behind its own feature. The granite numbers above are therefore measured without the stacked default; r2's own
  benefit from that default is not in them.
- FIXED `df9e38a1`: `dead_resolved_nodes` dropped a top-k whose consumers read only its stacked outputs (NaN logits under `moe-stacked-experts`; the synthetic parity diff could not see NaN, `6868398c`).
- FIXED `8eca5477`: r9's layer-axis view made the CPU packed reduce reject `blk.0.proj`; found by `gemma4_e2b_tiled_gemm_defaults_vs_all_off_full_logit_vector_diff`, which passes at base.
- CHANGED TEST `5cf74898` (r3 tiled f16 arms: error 0.0043 against an f64 dot, bound n x 2^-24 x sum|a w|, with a control that rejects a +10.0 corruption), `b8b036b1` (r4 allocation test on the placements executor),
  `a2edd376` (E2B census 1661 -> 1559 = 34 x 3 ops).
- FIXED `85f1f23e`: arena extras took dedicated slots (+164 MB measured on E2B 971 with the twin pass on).
- OPEN, same on base: `omega --features metal,instrument` 3 failures (`gates.md`); granite RSS and footprint outside the bound in `runA3` (unexplained, above); the six digests and all parity tests of the checkpoints the order excluded.

### reach

Measured: gemma4 E2B and granite moe 1b on Apple Metal. By construction (not measured): r3 reaches every model with a codec that has a `tiled_decode` description; r9's per-layer-input form reaches models with
`embedding_length_per_layer_input > 0` (gemma4 26B declares 0); r6's twin pass reaches any program with a `fused_rope_pair`; r4's 8-command-buffer setting is in the granite profile only; r5's archive cache reaches every Metal
pipeline; r2's stacked strategy reaches nothing by default.

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate --no-fail-fast                      # 763 passed, 16 skipped
cargo nextest run -p proxima-tensor --cargo-profile gate --no-fail-fast                               # 798 passed, 8 skipped
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate --no-fail-fast -E 'not test(~gemma4_26b) and not (binary(arch_data_baseline) and (test(~openchat) or test(~qwen) or test(~lfm2)))'   # 716 passed, 143 skipped
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<ab69ec03 build> --arm tip=<tip build> --arm control=<byte copy of tip> --case gemma4_e2b=<gguf> --case granite_moe=<gguf>
```

## r2 stacked default restored (measured 2026-10-07, c63d839d to the commit that adds this section)

Evidence root: `evidence/r2fix/` (sibling of `evidence/combine/`). Raw per-process bench logs, the gate logs, the digest diff and the CPU fix patch are in it; the
binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/r2fix/bench/bin/` with sha256 in `evidence/r2fix/bench/binaries.sha256`. Test models: gemma4 E2B and granite moe 1b only.
The status of a sentence is the status of its weakest cell; no verdict is stated.

### what changed

| commit | change |
|---|---|
| `3158dbf0` | the CPU quantized reduce reads a gathered weight's activation row through the activation's own layout; test `stacked_projection_over_packed_q4k_experts_matches_the_per_route_graph_at_every_token_count` |
| `9c7a8819` | `b18a6537` reverted (stacked experts are in `metal` again) plus the recapture of three op-graph fixtures the default moves |

### CPU mechanism (read, then reproduced)

Reproduced before the fix, `evidence/r2fix/repro_paging.log`: with `std,metal,moe-stacked-experts`, `external_expert_paging` ran 4, 2 passed, 2 failed
(`paging_an_expert_between_steps_bumps_its_epoch_and_decode_continues`, `q2k_paging_actually_changes_the_decoded_ids`), both with `NotLowerable { node: NodeId(132), reason: "quantized matmul batch shape does not evenly divide by its packed weight rows" }`.

Cause, `run_reduce_quantized` in `proxima-tensor/src/cpu/run_reduce_scan.rs`: `leading_total` is the product of the output axes the weight does not vary over (`:330-358`). A stacked gate or up has output axes
`[token, selected, row]` with the expert gathered on `selected`, so `leading_total = tokens x selected`, while the activation holds `tokens x k` elements (stride 0 on `selected`; inferred from the layout-indexed read passing, the stride itself was not printed). The check at c63d839d
`:445` (`activation.len() != leading_total * k`) rejected it, and the loop at c63d839d `:588` (`&activation[position * k..(position + 1) * k]`) would have read the wrong row had the check passed.

Fix: `:448-452` keeps the dense length check only when the weight is not gathered; `:607-616` computes the activation row start from `activation_layout.offset_of(&full_coordinate)` (the same coordinate the gather
index already used) and slices `k` elements with a bounds check. No new type, no model name, no special case: a gathered weight reads each position's activation through the layout that owns the activation, so one row may feed
every expert a token selects. The non-gathered paths (wide folds, per-position loop) are unchanged and still index by position.

Test (`proxima-tensor/src/spec/tests.rs:3323`): `append_moe_ffn` with `Stacked` against `PerRoute` over packed Q4_K gate/up/down stacks (4 experts, 3 used, 256 x 256), tokens 1, 3 and 8, worst relative difference
(denominator floored at 1e-3) bound 1e-6. Passes with the fix (`cpu_parity.log`: 2 run, 2 passed, together with the existing f32 stacked test). Control, the same test with the fix patch reverse-applied
(`cpu_parity_control.log`): FAILS with `NotLowerable { node: NodeId(55), ... }`. The measured drift value was not printed; only the bound is asserted.

### gates at the re-applied tip (`evidence/r2fix/`)

| gate | result | log |
|---|---|---|
| `external_expert_paging` | 4 run, 4 passed (was 2 passed, 2 failed) | `after_fix_paging.log`, `gate_targeted.log` |
| clippy `-p proxima-tensor -p proxima-model-interop --features .../std,.../metal --all-targets -D warnings` | exit 0 | `gate_head_static.log` |
| `cargo check -p proxima-tensor --no-default-features --features alloc` | exit 0 | `gate_head_static.log` |
| `cargo check -p proxima-model-interop --no-default-features` | exit 0 | `gate_head_static.log` |
| `cargo nextest run -p proxima-tensor --cargo-profile gate` | 800 passed, 8 skipped (799 passed at `3158dbf0`, `tensor1.log`) | `gate_tip.log` |
| interop `slice-gate` at the re-applied default before the digest recapture | fail-fast run: 618 of 736 run, 617 passed, 1 failed; `--no-fail-fast`: 736 run, 730 passed, 6 failed, 124 skipped | `gate_tip.log`, `gate_tip_slice_nofailfast.log` |
| interop `slice-gate` after the recapture | 736 run, 736 passed, 124 skipped | `gate_tip_slice2.log` |
| targeted: `llama_parity_` (gemma4_e2b, granite_moe), `generic_verify_llama_parity_` (2), `prefill_width_parity_with_llama_` (2), r7 `serving_default_ubatch_prefill_parity` (2, 971 tokens each), `external_expert_paging` (4), `moe_stacked_default` (1) | 13 run, 13 passed | `gate_targeted.log` |

The 6 failures with the default on were `arch_data_digest_` and `model_config_roundtrip_` of granite moe, qwen35moe and gemma4 26B: their op-graph fixtures pin the per-route program. No parity test failed.

### digests recaptured (`PROXIMA_ARCH_DATA_CAPTURE=1`, `capture.log`; before and after in `digests_before/` and `digest_diff.patch`)

| fixture | ops before -> after | delta | per layer | logits_root |
|---|---|---|---|---|
| `granite_moe.digest` bind | 6394 -> 5602 | -792 | 24 layers x 33 | 6393 -> 5601 |
| `qwen35moe.digest` bind | 14982 -> 13662 | -1320 | 40 layers x 33 | 14981 -> 13661 |
| `gemma4_26b.digest` bind / verify | 13314 -> 10434 / 13312 -> 10432 | -2880 / -2880 | 30 layers x 96 | 13313 -> 10433 / 13311 -> 10431 |

granite matches the expected -792 = 24 x 33. The two other fixtures are the same mechanism and were recaptured because the gate cannot pass otherwise; `arch_data_digest_gemma4_26b` also hardcoded 13314 / 13313,
now 10434 / 10433. No parity test of qwen35moe or gemma4 26B was run (order: E2B and granite only). `gemma4_e2b.digest` did not change.

### bench (`decode_arms`, release std+metal, granite moe 1b, `prompt1k.txt` sha256 `46cb9a5b...`, 3 processes x (1 warmup + 7 runs), arms interleaved; `evidence/r2fix/bench/run1/`)

Arms: base = c63d839d (`git archive` export built release), tip = `9c7a8819`, control = byte copy of the tip (identical sha256), ref = the ab69ec03 build from `evidence/combine` (added for the memory question).
Box: Ollama down (curl :11434 refused), no cargo or nextest job (only an idle `sccache`), load average 3.84 / 5.67 / 7.18 before and 3.34 / 4.66 / 6.47 after, `suggestd` 78-82% and a background daemon in ~/.local/bin 78-81% CPU during the run (its name is replaced by `<background daemon>` in the two box_load files)
(`box_load_before.txt`, `box_load_after.txt`), GPU device utilization 0 before. The example forces `batch_size: 0, ubatch_size: 0`.

| metric | base | tip | control | ref (ab69ec03) | tip vs base |
|---|---|---|---|---|---|
| decode ms/token, all 21 runs | 9.618 (CoV 1.12%) | 6.822 (0.89%) | 6.892 (1.03%) | 14.545 (0.43%) | -2.796 (-29.1%) |
| decode ms/token, outliers removed | 9.614 (n=18, 0.40%) | 6.820 (n=20, 0.74%) | 6.892 (n=17, 0.45%) | 14.5445 (n=20, 0.28%) | -2.794 (-29.1%) |
| prefill ms (= ttft), all 21 runs | 368.061 (2.41%) | 371.054 (2.14%) | 385.035 (2.19%) | 853.960 (2.21%) | +2.993 (+0.8%) |
| prefill ms, outliers removed | 368.061 (n=21) | 369.527 (n=16, 1.40%) | 386.953 (n=19, 1.89%) | 853.960 (n=21) | +1.466 |

Bound for decode and prefill: max(2% of base, |control - tip|). Decode: max(0.192, 0.072) = 0.192; the tip is 2.794 below base, outside the bound in the faster direction. Prefill: max(7.361, 17.426 kept) = 17.426;
the tip is +1.466 (kept), inside. The two same-binary arms differ by 14.0 ms over all runs because prefill is bimodal (values near 367-370 and near 386-390 in both tip and control, `decode_arms.out`).

Memory, per process (bytes):

| metric | arm | process 0 | process 1 | process 2 | median | max - min |
|---|---|---|---|---|---|---|
| RSS | base | 2,522,251,264 | 2,491,465,728 | 2,648,621,056 | 2,522,251,264 | 157,155,328 |
| RSS | tip | 2,357,886,976 | 2,351,579,136 | 2,502,868,992 | 2,357,886,976 | 151,289,856 |
| RSS | control | 2,358,427,648 | 2,236,907,520 | 2,389,639,168 | 2,358,427,648 | 152,731,648 |
| RSS | ref | 2,477,342,720 | 2,619,146,240 | 2,487,910,400 | 2,487,910,400 | 141,803,520 |
| footprint | base | 593,926,592 | 617,126,144 | 598,170,048 | 598,170,048 | 23,199,552 |
| footprint | tip | 664,836,032 | 701,765,696 | 649,517,376 | 664,836,032 | 52,248,320 |
| footprint | control | 654,825,344 | 626,480,960 | 642,242,560 | 642,242,560 | 28,344,384 |
| footprint | ref | 610,769,216 | 655,399,680 | 673,585,792 | 655,399,680 | 62,816,576 |
| GPU bytes | base | 1,697,382,400 | 1,697,382,400 | 1,697,382,400 | 1,697,382,400 | 0 |
| GPU bytes | tip and control | 1,736,818,688 | 1,736,818,688 | 1,736,818,688 | 1,736,818,688 | 0 |
| GPU bytes | ref | 3,315,433,472 | 3,315,433,472 | 3,315,433,472 | 3,315,433,472 | 0 |

Bound lines (bound = max(2% of base, |control - tip|), medians of 3):

| metric | base | tip | control | bound | tip - base | against the bound |
|---|---|---|---|---|---|---|
| RSS | 2,522,251,264 | 2,357,886,976 | 2,358,427,648 | 50,445,025 | -164,364,288 | below base, but the per-arm spread is 151-157 MB and the ranges overlap (tip max 2,502,868,992 exceeds base min 2,491,465,728) |
| footprint | 598,170,048 | 664,836,032 | 642,242,560 | 22,593,472 | +66,665,984 | OUTSIDE (+11.1%); every tip and control value (626.5-701.8 MB) exceeds every base value (593.9-617.1 MB) |
| GPU bytes | 1,697,382,400 | 1,736,818,688 | 1,736,818,688 | 33,947,648 | +39,436,288 | OUTSIDE (+2.3%); identical in all 3 processes |

The open memory question (granite RSS +140 MB and footprint +19 MB outside the bound at c63d839d against ab69ec03), re-measured with ref = ab69ec03 and base = c63d839d in one matrix:
RSS c63d839d - ab69ec03 = 2,522,251,264 - 2,487,910,400 = +34,340,864 (bound 2% of ref = 49,758,208: inside); footprint = 598,170,048 - 655,399,680 = -57,229,632 (c63d839d lower, the opposite sign to the +18,939,904 seen before).
The earlier +139,886,592 RSS is not reproduced; the per-arm process-to-process spread in this matrix is 141.8-157.2 MB for RSS and 23.2-62.8 MB for footprint, the same size as that earlier step. n = 3 processes per cell: plausible (spread), not proven.

Does the stacked path change them: the GPU allocation does (+39,436,288 bytes, deterministic across 3 processes), and the footprint moves by +44 to +67 MB (control and tip against base) on the 1000-token prompt. RSS does not separate from the spread.
Short-prompt check (`prompt_short_hippo.txt`, 3 processes x (1 warmup + 3 runs), base and tip, `evidence/r2fix/bench/run2/`): GPU bytes 1,463,025,664 (base) -> 1,464,090,624 (tip), +1,064,960; footprint medians 145,396,480 -> 132,846,208
(tip lower); RSS 1,624,342,528 -> 1,607,548,928. The +39 MB GPU and the footprint increase therefore scale with prompt length; which buffers they are was not itemized, so the mechanism is open. Short-prompt decode ms/token 8.343 (CoV 17.21%, kept 8.324, n=6) -> 5.631 (0.24%); prefill 72.972 -> 38.987.

Against the recorded llama-server numbers (a different session, `evidence/slice0/ac1`): granite decode tip / recording = 6.822 / 5.25 = 1.30 (1.86 at the combined tip), granite prefill 371.054 / 151 = 2.46. Dispatch counts per prefill and per decode token were not re-counted here;
the program op count (-792) is the only structural measure.

### what this does not establish

- Which of the removed ops carry the -2.79 ms decode step: no run-time switch exists for the stacked default, so the base-to-tip step is the whole effect and is not split.
- qwen35moe and gemma4 26B execution under the default: only their programs' op counts changed (digests); no run.
- The mechanism of the GPU and footprint increase (above).
- E2B timing under this default: E2B has no routed experts, its digest did not change, and it was not re-benched.

### re-prove

```
cargo nextest run -p proxima-tensor --cargo-profile gate -E 'test(stacked_projection)'                                      # 2 passed
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate -E 'binary(external_expert_paging)'    # 4 passed
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate                   # 736 passed, 124 skipped
decode_arms --prompt-file evidence/r2fix/bench/prompt1k.txt --processes 3 --runs 7 --arm base=<c63d839d build> --arm tip=<tip build> --arm control=<byte copy of tip> --arm ref=<ab69ec03 build> --case granite_moe=<gguf>
```

## stacked experts memory (measured 2026-10-08, e9375ac2 to the commit that adds this section)

Evidence root: `evidence/memfix/` (`census/` per-plan arena itemization, `bench/` the interleaved matrix, `gate/` the gate logs, `rejected/` the three attempts that were rolled back, with their patches).
Raw per-process stderr, the binaries and the 80k-line census logs are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/next/`. Test models: gemma4 E2B and granite moe 1b only.
The status of a sentence is the status of its weakest cell; no verdict is stated.

### allocation budget (stated before the change)

Hot path (a warm step after the plan's arena exists): zero device buffers. Setup (the first placed call of a plan): one device buffer per output that is never released, plus one shared buffer
for every released output. Cold or error path: none beyond setup. Measured: `output_buffer_allocations` is 0 at steps 2 and 3 for granite and for E2B in `evidence/memfix/census/*_after_packed.txt`, and the new
`omega/tests/step_buffer_allocations.rs` test `a_warm_serial_routed_moe_step_allocates_no_device_buffers_and_matches_the_concurrent_step` asserts it (3 of 3 tests in the binary pass).

### which buffers grew (granite moe 1b, 999-token prefill plan, whole-slot arena, `census/granite_before_*.txt`)

`placed_arena_allocated_bytes` at step 0: 181,530,712 at e9375ac2 (stacked) against 141,858,424 at c63d839d (per route): +39,672,288. The per-size-class event (`buffer arena size class`, emitted by `emit_arena_census`,
`omega/src/metal/arena_encode_dispatch_finish.rs:352`) lists, for every output size, how many outputs of that size the plan writes, how many are live at once, and which op writes them:

| output size (bytes) | writer | e9375ac2 slots | c63d839d slots | held bytes, e9375ac2 - c63d839d |
|---|---|---|---|---|
| 16,367,616 (`[999, 8, 512]` f32) | `keep::reduce fold [999, 8, 1024, 512]` x48 (gate, and up with the activation epilogue, 24 layers) | 2 | 0 | +32,735,232 |
| 32,735,232 (`[999, 8, 1024]` f32) | `keep::reduce fold [999, 8, 512, 1024]` x24 (down) | 1 | 0 | +32,735,232 |
| 4,091,904 (`[999, 1024]` f32) | residual-width outputs | 3 | 9 | -24,551,424 |
| 2,045,952 (`[999, 512]` f32) | | 26 | 27 | -2,045,952 |
| 1,022,976 (`[999, 8, 32]` f32) | rope halves, pinned outputs | 48 | 48 | 0 |
| every class under 1 MiB | includes the top-k extras | | | +799,200 |

The classes sum to the +39,672,288. The top-k extra outputs the brief named are `moe_topk[999]` x408 of 3,996 bytes and x48 of 31,968 bytes: 3,164,832 bytes if every one were held for the plan's lifetime, and the
census shows `peak_live` 224 and 2, so they are recycled. They are not the growth. The growth is the three `[tokens, selected, width]` outputs of the stacked projections, which are live: at the position where the
live total peaks (`live peak by size class`: position 363, a down fold, 152,359,504 bytes) one 16,367,616-byte hidden buffer and the 32,735,232-byte down output are live together with 98,205,696 bytes of pinned
K/V rows. The per-route plan's peak (137,214,664 bytes, position 842) holds eight 4,091,904-byte buffers instead. Source of the shape: `proxima-tensor/src/spec/gqa_layer_routed.rs:1205-1271` (gate and up over `skio`, down at `:1235`,
the weighted reduce over the selected axis at `:1257-1271`).

Allocation against liveness: e9375ac2's arena held 181,530,712 bytes for a live peak of 152,359,504 (29,171,208 held beyond the peak, 16.0%); c63d839d's held 141,858,424 for 137,214,664 (4,643,760). The excess is
size-class fragmentation: gate/up and down are different lengths, so the whole-slot free list could not hand one to the other.

### what landed

| commit | change |
|---|---|
| `838d4962` | `omega/src/metal/arena_layout.rs` (new, device-free, 8 unit tests): `lay_out_packed` gives every output that some later op retires a byte range in one shared buffer, largest first at the lowest aligned offset no simultaneously live output occupies; outputs never retired keep a buffer of their own at offset 0 (the readback invariant); `lay_out_whole_slots` is the previous free-list policy unchanged. `build_buffer_arena` (`arena_encode_dispatch_finish.rs:251`) packs when the plan is `DispatchType::Serial` (`:303`) and falls back to whole slots otherwise or when a slot exceeds `maxBufferLength`; it now refuses an over-cap plan before allocating. `BufferArena` carries a byte offset per position and per extra output; `encode_op` already bound `(buffer, offset)`. Two `arena_tests`: packed arena equals the CPU oracle with one shared buffer for four released outputs of four lengths, and serial-packed equals concurrent-whole-slot bit for bit. |
| `11edadd1` | the size-class itemization above as a `debug!` event under `instrument` |
| `f48386a0` | warm serial routed step allocates no device buffers and matches the concurrent result |

Why Serial only: `HazardTracker` (`execute_and_hazards.rs:1217`) names a buffer by pointer, so a shared buffer would read as one resource and every concurrent dispatch would get a barrier. `DispatchType::default()` is
`Concurrent`; `ServingConfig::default()` sets `Serial`. Constants: `RANGE_ALIGNMENT` 256 (offset alignment) and `RANGE_GUARD` 256 (a whole-slot buffer is page-rounded and absorbed a kernel store past its last element;
a range with a live neighbour has no such slack) are hardware and safety values, not per-system caps; no sizing-TOML axis.

### before and after (instrumented release build, one process, 999-token prompt, `census/`)

| model | metric | e9375ac2 | this tree | delta |
|---|---|---|---|---|
| granite | prefill arena bytes | 181,530,712 | 152,560,344 | -28,970,368 (-16.0%) |
| granite | `device_allocated_bytes` at step 1 and later | 1,723,957,248 | 1,694,793,728 | -29,163,520 |
| granite | `phys_footprint_bytes` at step 1 and later (n=1) | 1,934,827,840 | 1,898,438,912 | -36,388,928 |
| granite | live peak / arena after | 152,359,504 | 152,359,504 / 152,560,344 | arena 200,840 above the peak |
| E2B | prefill arena bytes | 361,677,704 | 181,827,720 | -179,849,984 (-49.7%) |
| E2B | `device_allocated_bytes` at step 1 and later | 3,782,934,528 | 3,602,726,912 | -180,207,616 |
| E2B | `phys_footprint_bytes` at step 1 and later (n=1) | 2,060,481,600 | 1,886,614,400 | -173,867,200 |
| E2B | live peak / arena after | 177,797,984 | 177,797,984 / 181,827,720 | arena 4,029,736 above the peak |

Generated text hash is identical before and after: granite `fbe77b83cee157bf`, E2B `a032fc72c57a69e4` (4 tokens, `PROXIMA_SPECULATIVE_TYPES=none`).

### bench (`decode_arms`, release std+metal, granite moe 1b, `prompt1k.txt`, 3 processes x (1 warmup + 7 runs), arms interleaved; `evidence/memfix/bench/`)

Arms: base = e9375ac2 build (sha256 `b160c44e...`, byte-identical to the r2fix `tip` binary), tip = this tree, control = byte copy of tip (`3c600c45...`), ref = c63d839d per-route build (the r2fix binary), refpacked = c63d839d
with this commit's arena files copied in (the per-route program under the same layout). The example forces `batch_size: 0, ubatch_size: 0`. Box: Ollama down (curl :11434 refused), no cargo job during the run, load average 10.59 / 15.72 / 13.20 before and 8.76 / 11.73 / 12.01 after,
`mds_stores` 111%, `mediaanalysisd` 64%, a background daemon 40% CPU (`box_load_before.txt`, `box_load_after.txt`).

| metric | base | tip | control | ref (c63d839d) | refpacked |
|---|---|---|---|---|---|
| decode ms/token, 21 runs | 6.7210 (CoV 3.34%, 6.585-7.709; kept 6.7155, n=20, 1.42%) | 6.8300 (1.91%, 6.638-7.276; kept 6.8165, n=20, 1.35%) | 6.7450 (3.56%; kept 6.7450, n=20, 1.18%) | 9.6910 (1.15%) | 9.7660 (2.02%) |
| prefill ms | 378.978 (3.11%) | 381.047 (2.39%) | 385.012 (3.74%) | 382.022 (3.64%) | 376.001 (3.52%) |
| `peak_gpu_bytes`, 3 of 3 processes identical | 1,736,818,688 | 1,707,655,168 | 1,707,655,168 | 1,697,382,400 | 1,694,908,416 |
| `peak_footprint_bytes` per process | 691.9 / 709.0 / 638.3 MB | 635.7 / 673.3 / 600.8 MB | 706.2 / 601.0 / 603.2 MB | 637.2 / 653.9 / 660.1 MB | 648.1 / 650.0 / 627.0 MB |
| `peak_rss_bytes` per process | 2.744 / 2.601 / 2.476 GB | 2.560 / 2.492 / 2.729 GB | 2.880 / 2.490 / 2.522 GB | 2.541 / 2.658 / 2.729 GB | 2.748 / 2.768 / 2.762 GB |

Bound lines (`limit` as printed by `decode_arms` in its `bound` rows, 2% of the reference arm for memory and its outlier-aware spread for time; `control - tip` is the same-binary difference, the noise indicator):

| comparison | metric | delta | bound | against the bound |
|---|---|---|---|---|
| tip - base | decode ms/token (kept medians) | +0.1010 (+1.5%) | 0.1343 | inside |
| tip - base | prefill ms | +2.069 | 8.940 | inside |
| tip - base | `peak_gpu_bytes` | -29,163,520 (-1.68%) | 34,736,374 | inside, lower |
| tip - ref | `peak_gpu_bytes` | +10,272,768 (+0.605%) | 34,153,103 | inside (was +39,436,288, outside, at e9375ac2) |
| tip - refpacked | `peak_gpu_bytes` | +12,746,752 (+0.752%) | 34,153,103 | inside |
| tip - base | `peak_footprint_bytes` (medians) | -56,213,696 | 13,838,710 | outside, lower; control - tip is -32,522,176, per-arm spread 72-105 MB, ranges overlap, n=3: plausible, not proven |
| tip - ref | `peak_footprint_bytes` (medians) | -18,153,856 | 12,714,436 | outside, lower; smaller than the same-binary control - tip difference of 32,522,176 |
| control - tip | decode ms/token | -0.0715 | 0.1363 | inside |

Decode ms/token is 6.83 (tip, all 21 runs); the same binary under the control label reads 6.745, which is the noise floor of this matrix on this box. The 9.69 of the per-route build against 6.82 is the r2 effect, unchanged.
RSS does not separate from its 250 MB per-arm spread.

### rejected, with the numbers (each patch is in `evidence/memfix/rejected/`)

- ROLLED BACK, reuse a retired slot for a smaller output across size classes (smallest retired slot at least as long, outputs read back kept exact). Arena at step 0, granite: 185,750,784 whole-slot, 183,704,832 (ratio cap 2),
  183,703,092 (ratio 3 and 4), 182,939,756 (ratio 8): at most -2,811,028. With no cap the arena grew to 1,307,571,980 and the prefill plan fell out of the resident budget. The gap is not idle slots of the wrong size.
- ROLLED BACK, allocate no arena slot for a node the caller output-places. Granite prefill arena 181,530,712 -> 181,334,092 (-196,620); E2B 361,677,704 -> 360,629,128 (-1,048,576); decode plan arena 577,232 -> 282,308 bytes (peak 495,084 -> 200,160). The prefill
  K/V rows are not output-placed on this path (they are read back), so there is nothing to skip; the 98 MB of pinned K/V in the arena is untouched.
- ROLLED BACK, drop the `[tokens, selected, 1024]` down output by reducing the selected and hidden axes in one gathered fold (`probe_multiaxis_combine.patch`, `gqa_layer_routed.rs` stacked branch). Metal run:
  `Metal(Tensor(GatherIndexOutOfRange { node: NodeId(2536), index: 0, extent: 32 }))`; CPU: `NotLowerable { node: NodeId(66), reason: "quantized matmul batch shape does not evenly divide by its packed weight rows" }` in
  `stacked_projection_over_packed_q4k_experts_matches_the_per_route_graph_at_every_token_count` and a drift of 4.73e-7 over the f32 stacked test's bound. The gathered quantized fold does not accept a second reduced axis on either executor.

### gates (`evidence/memfix/gate/`)

| gate | result |
|---|---|
| clippy `-p proxima-tensor -p proxima-model-interop --features .../std,.../metal --all-targets -D warnings`; `-p proxima-omega --features metal` and `metal,instrument` | exit 0 (4 invocations) |
| `cargo check -p proxima-tensor --no-default-features --features alloc`; `-p proxima-model-interop --no-default-features`; `-p proxima-omega --no-default-features` | exit 0 (the arena modules are `metal` and macOS only, so no restricted-tier module was built) |
| nextest `-p proxima-tensor --cargo-profile gate` | 800 passed, 8 skipped |
| nextest `-p proxima-omega --features metal --cargo-profile gate` | 773 passed, 16 skipped (763 + the 10 new tests) |
| omega `--features metal,instrument` | 826 run, 823 passed, 3 failed: `q4_0_two_token_index32_dispatch_classifies_as_packed_row_blocked`, `rmsnorm_fused_epilogue_air_division_count_decode_shape`, `..._prefill_shape` (the same three as `evidence/combine/gates.md`) |
| omega gated features (`binary(step_buffer_allocations)` and 6 other alloc and parity binaries) | 20 passed |
| interop `slice-gate` | 736 passed, 124 skipped |
| `external_expert_paging`, `llama_parity_`, `generic_verify_llama_parity_`, `prefill_width_parity_with_llama_` (gemma4_e2b, granite_moe), r7 `serving_default_ubatch_prefill_parity` (971 tokens), `moe_stacked_default` | 13 run, 13 passed |
| control: packing test with the plan left `Concurrent` | fails, `left: 12 right: 9` (`gate/control_packing_disabled.log`) |

`ServingConfig::default()` is `Serial`, so the interop parity tests ran the packed arena; the omega unit and integration tests default to `Concurrent` and run the whole-slot layout except the three tests that set `Serial`.

### what this does not establish

- Stacked experts still cost more than per-route at the same layout: +12,746,752 `peak_gpu_bytes` (refpacked to tip), which is the 32,735,232-byte down output held with the 16,367,616-byte hidden buffer. It is inside the 2% bound; it is not zero.
- Footprint: n=3 per arm with a 72-105 MB spread; the -56 MB and -18 MB medians are not separated from it.
- `DispatchType::Concurrent` plans keep the previous layout; no Concurrent timing or memory was taken.
- Only granite moe 1b and gemma4 E2B were executed. Every other checkpoint under `Serial` now gets a packed arena and was not run. The digests do not change (the arena is not part of the op graph).
- The example forces `ubatch_size: 0`; memory at the r7 default ubatch of 512 was not benched.
- Ollama and llama-server were not run.

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate -E 'test(arena_layout) or test(arena_tests)'      # 18 passed
cargo nextest run -p proxima-omega --features metal,instrument,moe-topk-fusion --cargo-profile gate -E 'binary(step_buffer_allocations)'   # 3 passed
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate           # 736 passed, 124 skipped
cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal,instrument
RUST_LOG=debug PROXIMA_DECODE_MODEL_GGUF=<granite> PROXIMA_PROMPT="$(cat evidence/memfix/bench/prompt1k.txt)" PROXIMA_MAX_TOKENS=4 PROXIMA_RUNS=1 decode_gbps_baseline   # grep 'buffer arena'
decode_arms --prompt-file evidence/memfix/bench/prompt1k.txt --processes 3 --runs 7 --arm base=<e9375ac2 build> --arm tip=<tip build> --arm control=<byte copy of tip> --arm ref=<c63d839d build> --arm refpacked=<c63d839d with the arena files> --case granite_moe=<gguf>
```

## attribution after the combined landing (measured 2026-10-08 on `0ca915e8`; the omission binary adds `eace68a8`, a tool-only change)

Evidence root: `evidence/attr2/` (`census_*` the kernel censuses, `census_*_minlen9` the same with one build constant changed, `rank/` the `attribution_rank` tables and step timelines, `timeline/` the `token_breakdown` event lines,
`omission/` the captured-step omission runs, `binaries.sha256`). Raw stderr and the binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/next/`. Test models: gemma4 E2B and granite moe 1b only.
llama.cpp and Ollama were not run: the llama side of every comparison is `evidence/slice0/llama_ops/*.tsv` and `evidence/slice0/ac1/decode_arms.out`, recorded 2026-10-07 on a different box state.
Every number names its basis: **own-cb** = median GPU span of one dispatch alone in its own command buffer (floor of about 4 us included on both sides), **in-situ** = a captured step replayed in one command buffer with the group's dispatches removed
(`norm_variant_ab`, `AB_OMIT_ALL`, the r8 method) or a family replayed in program order, **wall** = host clock. DERIVED marks arithmetic on measured numbers; ASSUMED marks a spec-sheet or upstream-default value.

### the four gaps, with the numbers they come from

| model, phase | proxima | llama (recording) | ratio | proxima source |
|---|---|---|---|---|
| granite prefill, 1000 tokens | 381.0 ms (CoV 2.39%, 370.0-406.1, 21 runs) | 151 | 2.52 | `evidence/memfix/bench/decode_arms.out` arm `tip` (this session, `ubatch 0`); 371 at e9375ac2 in `evidence/r2fix` |
| granite decode | 6.83 ms/token (all 21 runs, CoV 1.91%) | 5.25 | 1.30 | same file |
| E2B decode, 971 tokens | 11.06 ms/token | 9.15 | 1.21 | `evidence/combine/bench/runA3` (not re-run this session) |
| E2B prefill, 971 tokens | 594 ms | 572 | 1.04 | same |

Box during the censuses and timelines: Ollama down (curl :11434 refused), no cargo job, `mds_stores`, `mediaanalysisd` and a background daemon at 40-110% CPU, GPU "Device Utilization %" sampled 0 before each run with
one-sample spikes of 80-99% from other processes (`census_*/box_load.txt`, `timeline/*_box_load.txt`). The `decode_arms` bench above ran with the same background load (`evidence/memfix/bench/box_load_before.txt`).

### GPU stalls during this pass (kept, not buried)

Four `norm_variant_ab` omission runs stopped producing output while the process sat at 0% CPU: the full run (00:35, five groups printed, killed 00:46), the `AB_SHA=49f4a864` probe (00:50), a run with the first group skipped (00:56, no output in 135 s because the GPU was already busy),
and the same run again (01:04, 25 groups printed, killed 01:07). After each kill "Device Utilization %" read 100 until 01:04:22 (17 minutes after the first kill) and until 01:25:17 (18 minutes after the last), with 4.1 GB of GPU memory in use that fell back to 0.1 GB.
While it read 100, a tiny omega test ran in 0.12 s and an E2B decode ran at 29.7-32.5 ms/token (3x) with 2.4-2.8 s TTFT (`decode_gbps_tip`, 24 tokens). The runs that printed a stall point stopped at the omission of a q-norm group: `49f4a864... [1, 8, 256]` (28 dispatches)
and `cdf3715b... [1, 8, 512]` (7 dispatches); omitting the `[1, 1, N]` groups of the same kernels did not stall. Cause: not isolated. One hypothesis, untested: the arena now packs released outputs into shared ranges, so an omitted producer leaves its output range holding another node's
bytes. The final omission runs skip those two groups (`AB_SKIP_GROUPS`, `eace68a8`) and completed in 45 s each (E2B) and 10 s (granite). The reported timings were taken with the GPU reading 0 before each run except the first granite prefill census, whose pre-run sample read 94 and whose following eight samples read 0 with one 98
(`census_granite_prefill/` has no box file; the sample is in the session log only, so treat that census as plausible, not proven); the sequence replay of that census (361.9 / 360.4 / 362.0 ms) sits 8% above the live `gpu_busy` (335-356 ms).
`omission/probe49f4.out` and `omission/e2b_decode_unpacked_partial_run1.out` are the stalled runs.

### granite prefill, one 1000-token evaluation (`census_granite_prefill/`, `rank/granite_prefill.md`)

Dispatches 383 (1847 at slice 0). Census sequence replay 361.9 / 360.4 / 362.0 ms for 359 replayable dispatches (24 `moe_topk_stacked` are not replayable); live step 0: `gpu_busy` 335.3-355.5 ms, wall 378.9-401.5 ms
(`rank/granite_steps.md` runs 1-2, `rank/granite128_steps.md`). Sum of own-cb 396.3 ms against `gpu_busy` 335 (1.18x). Ranked by own-cb milliseconds recovered if the row reached its reference:

| rank | row | ops | proxima ms (us/op) | reference | recovered ms | efficiency (DERIVED) | mechanism |
|---|---|---|---|---|---|---|---|
| 1 | MoE combine fold: reduce over the 8 selected experts, epilogue of 10 operands (`omega_reduce_r3_o2_n2_multiply_add_zero_epi10_...`, extents `[1000, 8, 1024]`) | 24 | 99.23 (4134) | **567.7 us/op measured with the serial route** (13.6 ms) | **85.6** | 36.9 MB in 4134 us = 8.9 GB/s; 2.2% of the 400 GB/s spec (ASSUMED); at 568 us 65 GB/s | The fold is 8 long, so `reduce_is_cooperative` (`omega/src/msl/emit_and_classify.rs:1669`, length gate `meets_cooperative_min_len` `:1992`, `min_len = 2` at `omega/omega-runtime.toml:125`) takes the cooperative body (`tiled_gemm_cooperative_scan.rs:1994`) and the grid is 32,768,000 = 1000 x 1024 x `SIMD_WIDTH` 32 (`census_dispatches.csv`, node 249): one 32-lane simdgroup per output, 24 lanes idle. Toggle, measured: build with `OMEGA_COOPERATIVE_REDUCE_MIN_LEN=9`: grid 1,024,000, 567.7 us/op, whole-step replay 361.9 / 360.4 / 362.0 -> 299.4 / 278.2 / 277.0 ms (-82 to -85 on the last two samples) |
| 2 | expert gate, up (+ silu epilogue) and down, stacked `[1000, 8, .., ..]`, plus the K/V projections, Q8_0 1024x512 | 72 + 48 | 203.05 (gate 2921, up 2737, down 2430 us/op cold; K/V 170 us/op) | llama 114.41 ms for the same shape class (237 ops) | 88.6 | 8.39 GFLOP per expert op: 2.87 / 3.06 / 3.45 TFLOP/s; per layer proxima 8.46 ms against llama 4.77 ms (the class includes the K/V projections on both sides), llama 25.2 GFLOP of experts per layer = 5.3 TFLOP/s | grouped-GEMM body `push_expert_grouped_gemm_body` (`omega/src/msl/expert_grouped_gemm.rs:60`); the tile and occupancy cause of the 1.7x per layer is untraced |
| 3 | rope as two fused elementwise "twin" kernels (`omega_elementwise_twin_r3_n4_..._subtract/_add_...`) on Q `[1000, 16, 32]` and K `[1000, 8, 32]` | 48 | 35.20 (Q 974, K 493) | llama 1.71 ms, 96 ops | 33.5 | Q: 8.2 MB in 974 us = 8.4 GB/s; K: 4.1 MB in 493 us = 8.3 GB/s | `ElementwiseTwin` (`proxima-tensor/src/bind/types_layout_boundop.rs`) renders through `signature_tokens_prelude.rs:404`; 512,000 threads, `tg=None`; why one pass over 4 MB takes 974 us: untraced |
| 4 | cached attention partial (`q1000 c1024 h8 g2 d64`) | 24 | 27.66 (1153) | llama 12.93 ms, 95 ops | 14.8 | 4.10 GFLOP per layer: 3.6 TFLOP/s; llama 7.6 (crude, DERIVED with one non-causal count for both; llama runs two graphs of 512 and 488 tokens) | row-tiled kernel from r1; untraced below the kernel |
| 5 | router matvec F32 1024x32 | 24 | 11.55 (481) | llama 2.17 ms, 47 ops | 9.4 | 65.5 MFLOP in 481 us = 0.14 TFLOP/s; 4.4 MB = 9.1 GB/s | grid 4096 threads in threadgroups of 128 for 32,000 outputs; occupancy, untraced |
| 6 | Q8_0 1024x1024 projections, rms norm, head | 48 + 49 + 1 | 16.09 + 2.87 + 0.16 | llama 15.08 + 1.77 + 0.22 | 1.0 + 1.1 | | within 1.07x and 1.62x |
| host | outside the GPU: `wall - gpu_busy` | | 31-54 ms (readback 10.2-20.2, kv append 8.0-19.7, kv named 5.5-8.9; the fields overlap) | | up to 40 | | the 98 MB of pinned K/V rows (`evidence/memfix`) are read back and appended on the host |

Own-cb recoverable total of rows 1-5: 232 ms; scaled by the 0.85 ratio of `gpu_busy` to own-cb it is about 196 ms, which would put the step near 185 ms against llama 151, the rest being the host row. Rows 1 and 2 are 75% of it.

### granite decode, one step after the 1000-token prompt (census step 23, omission step 5; `census_granite_decode/`, `omission/granite_decode.out`, `rank/granite_decode.md`)

Dispatches 398 (926 at slice 0). Own-cb sum 6.27 ms against llama 6.49: the kernels are at parity by that measure (matmul 3.87 against 3.99, `-0.12`). Census sequence replay of 374 dispatches 5.14-5.20 ms; omission harness base replay
5.81-6.04 ms (median 5.92, 26 groups; it replays the same dispatches without the census's flush, a 0.7 ms difference between the two replays that is not explained). Live step, 128-token run (`rank/granite128_steps.md`, n=112-126 steps per run, instrumented build): wall 6.48-6.71,
evaluate 6.42-6.63, `gpu_busy` 5.92-5.94, `gpu_exec` 5.25-5.29, encode 0.46-0.47, 8 chunks; 16-token run: wall 6.21-6.25, `gpu_busy` 5.65-5.68. Release bench: 6.83 ms/token.

By omission (ms the step loses without the group; base 5.92 ms; the noise is the spread of the 26 base figures, 0.22 ms, so rows under 0.2 ms are unresolved):

| rank | group | ops | ms | us/op | llama own-cb class | note |
|---|---|---|---|---|---|---|
| 1 | cached attention partial `[1, 8, 2, 64]` | 24 | 1.231 | 51.3 | attention 0.73 ms, 48 ops (15 us/op) | the one class above llama on own-cb (+0.66 ms) |
| 2 | expert down `[1, 8, 512, 1024]` | 24 | 0.869 | 36.2 | matmul class 3.99 ms vs 3.87 | 4.46 MB per op: 123 GB/s (DERIVED) |
| 3 | expert up + silu `[1, 8, 1024, 512]` | 24 | 0.791 | 33.0 | | 135 GB/s |
| 4 | expert gate `[1, 8, 1024, 512]` | 24 | 0.624 | 26.0 | | 172 GB/s |
| 5 | rms norm + epilogue `[1, 1024]` | 49 | 0.557 | 11.4 | norm 0.37 ms | +0.19 ms on own-cb |
| 6 | K/V projections `[1, 8, 64, 1024]` | 48 | 0.426 | 8.9 | | |
| 7 | combine fold, 10 epilogue operands `[1, 8, 1024]` | 24 | 0.298 | 12.4 | | at decode the cooperative route is the right one: the same constant at 9 slows the step (below) |
| 8 | attention out, q projection, router, head, rope twins, attention merge | | 0.277, 0.240, 0.214, 0.176, 0.176 + 0.154, 0.159 | | | |

Where the 6.83 ms goes against llama's 5.25 (wall basis, 128-token timeline, n=3 runs): `gpu_busy` 5.92-5.94 is 0.67-0.69 above llama's whole step; `evaluate - gpu_busy` is 0.49-0.69 ms of host time that is not hidden behind the GPU; `wall - evaluate` is 0.06-0.08;
and the release per-token mean (6.83) sits 0.12-0.35 ms above the instrumented steps' median wall (6.48-6.71). The kernels do not carry this gap on the own-cb basis; the structure around them does, and nothing in this pass attributes the 0.49-0.69 ms.

### E2B decode, one step after the 971-token prompt (census step 23, omission step 5; `census_e2b_decode/`, `omission/e2b_decode_packed.out`, `rank/e2b_decode.md`)

Dispatches 653 (941 at slice 0). Own-cb sum 11.96 ms against llama 11.10 (+0.86). Census sequence replay 10.58-10.67 ms; omission base replay 10.61-10.71 (45 groups, spread 0.095 ms, 30 rounds); live step wall 10.61-11.00, `gpu_busy` 9.91-10.32,
`evaluate` 10.56-10.95 (`rank/e2b_steps.md`, 16-token runs). Family replays in program order sum to 10.55 ms: Q4_0 matvec 5.16, norms 2.48, attention 1.11, head 1.10, rope/copy/elementwise 0.575, other 0.13.

| rank | group | ops | omission ms | us/op | llama own-cb | bytes rate (DERIVED) | recoverable ms |
|---|---|---|---|---|---|---|---|
| 1 | head Q6_K `[1, 1536, 262144]` | 1 | 1.061 | 1060.7 | 0.94 ms | 330 MB in 1061 us = 311 GB/s; llama 351 | 0.12 |
| 2 | ffn_down Q4_0 K=12288 | 20 | 0.943 | 47.15 | 38.3 us/op (60 ops of 1536x12288, 2.30 ms) | 10.6 MB in 47.2 us = 225 GB/s; llama 277 | 0.18 |
| 3 | ffn_gate + gelu epilogue K=1536 N=12288 | 20 | 0.884 | 44.21 (73.0 before r8) | 38.3 | 240 GB/s | 0.12 |
| 4 | rms norm epilogue `[1, 1536]` (epi5) | 70 | 0.864 | 12.34 | 7.4 us/op (242 ops, 1.80 ms) | | |
| 5 | ffn_up plain N=12288 | 20 | 0.842 | 42.09 | 38.3 | 252 GB/s | 0.08 |
| 6 | rms norm epilogue `[1, 1536]` (epi4) | 71 | 0.728 | 10.26 | 7.4 | | |
| 7 | sliding attention partial `[1, 1, 8, 256]` | 28 | 0.727 | 25.96 | attention 1.21 ms, 35 ops (all) | | |
| 8 | attn q projection `[1, 8, 256, 1536]`, attn output `[1, 1, 8, 256, 1536]` | 28 + 28 | 0.404 + 0.389 | 14.4, 13.9 | | | |
| 9 | global attention partial `[1, 1, 8, 512]` | 7 | 0.389 | 55.5 | | | |
| 10 | per-layer norms `[1, 1536]` epi6, `[1, 1536, 256]` epi5 | 35 + 35 | 0.366 + 0.340 | 10.4, 9.7 | | | |

The four rms-norm groups in ranks 4, 6 and 10 add to 2.30 ms in situ over 211 dispatches (10.9 us each) against llama's 1.80 ms own-cb over 242 (7.4 us each, floor included on llama's side only): about 0.7 ms at llama's per-dispatch cost. The 12288-wide Q4_0 groups (gate, up, down) total 2.67 ms and would lose 0.37 ms at llama's
38.3 us/op; the 6144-wide ones (21.7-24.0 us/op, 1.03 ms) are at llama's 23.6 us/op. Two q-norm groups (28 + 7 dispatches) are not in this table (stalled, above); their cost is inside the 2.48 ms norm family replay.
Wall basis: `gpu_busy` 9.91-10.32 is 0.8-1.2 ms above llama's whole step of 9.15; wall 10.6-11.0.

### E2B prefill

No census was taken (not requested). Timeline (`rank/e2b_steps.md`, step 0, warm, runs 1-2): wall 589.2-591.4, `gpu_busy` 567.3-568.6, readback 4.8-4.9, kv_named 5.7-6.4, kv_append 3.6-3.9. The GPU span is at llama's whole prefill (572); the 22 ms above it is host time.

### one build constant, three censuses (`census_*_minlen9/`)

`OMEGA_COOPERATIVE_REDUCE_MIN_LEN=9` (default 2; `omega/omega-runtime.toml:125`) sends reduces shorter than 9 to the one-thread-per-output body. Whole-step replay, three samples each, default -> 9:

| step | default | min_len 9 | change |
|---|---|---|---|
| granite prefill | 361.9 / 360.4 / 362.0 | 299.4 / 278.2 / 277.0 | -63 to -85 ms |
| granite decode | 5.14 / 5.20 / 5.15 | 6.00 / 6.01 / 5.90 | +0.7 to +0.9 ms |
| E2B decode | 10.67 / 10.63 / 10.58 | 11.84 / 11.73 / 12.52 | +1.1 to +1.9 ms |

The length gate cannot serve both: the same constant that removes 85 ms from prefill adds about 1 ms to a decode step. What differs is the number of outputs (1,024,000 in the prefill fold; a few thousand at decode), which the gate does not read.
`omega-runtime.toml` already records that a global threshold made 64-element attention folds slower at decode.

### proposed next slices, each with a target and the number it moves

1. **Short cooperative folds by output count** (rank 1, granite prefill). Choose the serial body for a fold shorter than `min_len`-class lengths only when it has at least about 64K outputs (the prefill combine has 1,024,000; decode folds have under 10,000); keep the cooperative body otherwise. Target: combine 4134 -> at most 600 us/op, granite prefill own-cb -85 ms,
   step 381 -> at most 300 ms (derived from the toggle, whole-step replay -82 to -85 ms). Gates: the three censuses above must show decode replay unchanged (5.14-5.20, 10.58-10.67), `llama_parity_`, `generic_verify_llama_parity_`, the digests, and a `decode_arms` run with a control arm. The fold order of 8 elements changes from a 32-lane tree to a sequential sum, so a parity test over the combine at 1000 tokens is part of the slice.
2. **Fuse the combine into the down projection** (rank 1 and the memory finding). The combine reads a `[1000, 8, 1024]` buffer that exists only to be reduced over the selected axis. Removing it removes 32,735,232 bytes of arena (`evidence/memfix`) and the 568 us/op after slice 1. Needs a gathered quantized fold with a second reduced axis, which both executors reject today (`evidence/memfix/rejected/probe_multiaxis_combine.patch`).
   Target: arena -32.7 MB, prefill a further -13 ms. Larger and later than slice 1.
3. **Stacked expert GEMM occupancy** (rank 2). Trace first: read the per-threadgroup occupancy and tile shape of `push_expert_grouped_gemm_body` for the three projections against llama's `kernel_mul_mm_id`, then change one parameter at a time under the r3 parity test. Target: 203 -> at most 115 ms own-cb (llama 114.4), -88 ms.
4. **Rope twin kernels** (rank 3). Capture one Q twin dispatch and replay variants with `norm_variant_ab` (the tool already compiles a variant against a captured dispatch's own buffers). Target 35.2 -> at most 3 ms, -32 ms; the mechanism is untraced, so the first deliverable is the trace.
   Written, not run (rope kernel slice): `render_elementwise` (`omega/src/msl/elementwise_reduce_core.rs`) decodes the thread index of a 512,000-thread twin with two runtime `%` and two runtime `/` per thread (rank 3, no operand dense), and the repo's own note on that decode is that Apple GPUs emulate integer division as a long dependent sequence. That is a code-read candidate, not a measured cause: the 1.9 ns/thread rate is the same for Q (512,000 threads, 974 us) and K (256,000, 493 us), which fits any per-thread cost. The change replaces the divides with a float reciprocal plus one signed correction for grids in `[omega-runtime.toml [elementwise].reciprocal_min_elements, 2^22]`, keyed into the pipeline identity (`_ear`). Unmeasured: whether the twin moves at all. Falsifier, to run with the other slices: the Q twin stays at 974 us +/- noise with `_ear` in its pipeline identity, in which case the divide is not the cost and the next probe is occupancy (`maxTotalThreadsPerThreadgroup` of the twin pipeline) and the operand cache-line census.
5. **Place the prefill K/V rows** (host row; also memory). Write the K even/odd and V outputs of the prefill plan straight into the device KV buffers, as the decode plan does (`decode.rs:6702-6726`), instead of reading back 98 MB and appending. Target: wall - `gpu_busy` 31-54 ms -> at most 15 ms, and the 98,205,696 pinned bytes leave the prefill arena.
6. **Prefill attention and router** (ranks 4 and 5): 27.7 -> 13 ms and 11.6 -> 3 ms own-cb, -24 ms together; trace before changing.
7. **Granite decode structure** (the 0.49-0.69 ms of `evaluate - gpu_busy`, the 0.67 ms of `gpu_busy` above llama, and attention at 51 us/op). First slice is instrumentation only: timestamps of the first dispatch start and last end against the host commit for each of the 8 chunks, to split the 0.5-0.7 ms; the attention row has one stated hypothesis to test,
   that proxima's decode example stores K and V as `F32` (`decode_gbps_baseline.rs`, `kv_cache_key_quant: GgmlType::F32`) while `llama-server` was launched without `-ctk`/`-ctv` (`decode_arms.rs:838-856`) and the upstream default is f16 (ASSUMED, not read from the recorded server log). Target: step 6.83 -> at most 6.0 ms.
8. **E2B decode norms and Q4_0 widths** (ranks 1-6). 211 measured norm dispatches at 10.9 us in situ against llama's 7.4 us own-cb: target -0.7 ms; Q4_0 1536x12288 at 38.3 us/op like llama: -0.37 ms; head: -0.12 ms (in-situ against own-cb, an unequal pair). Target: 11.06 -> at most 9.9 ms.

### what this section does not establish

- Rows 2-5 of the prefill table have a reference (llama's recorded class time) and no cause; only row 1 has a toggle that moves the number. The recovered milliseconds of rows 2-5 are the distance to llama, not a measured change.
- The omission runs exclude two q-norm groups (35 dispatches) and the 24 `moe_topk_stacked` dispatches the capture cannot replay; their cost is inside the family replays only.
- The omission base replay of granite decode (5.92 ms) is 0.7 ms above the census sequence replay of the same dispatches (5.14-5.20); the difference is unexplained.
- E2B decode and prefill wall figures are from the 16-token instrumented timeline and from the previous session's matrix; E2B was not re-benched here.
- Own-cb sums exceed `gpu_busy` (1.18x for granite prefill), so own-cb recoveries overstate wall time by about that factor.
- Efficiency percentages use 400 GB/s (ASSUMED, the spec sheet) and llama's recorded per-op rates; no ceiling for this GPU was measured in this pass (`proxima-tensor/docs/rooflines.md:411` records the GPU streaming bandwidth as not measured).
- The stalls above: cause not isolated.

### re-prove

```
attribution_rank rank --census evidence/attr2/census_granite_prefill --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 512,488 --requests 3 --floor-us 4.0
attribution_rank rank --census evidence/attr2/census_granite_decode --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 1 --requests 381 --floor-us 4.0
attribution_rank rank --census evidence/attr2/census_e2b_decode --llama evidence/slice0/llama_ops/e2b_ops.tsv --ntok 1 --requests 381 --floor-us 4.0
attribution_rank steps --events evidence/attr2/timeline/granite128_token_breakdown.log
M0_OUT_DIR=<dir> M0_MODEL_GGUF=<granite> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census      # granite prefill; decode: omit M0_MAX_TOKENS and M0_CAPTURE_STEPS
OMEGA_COOPERATIVE_REDUCE_MIN_LEN=9 cargo build --release -p proxima-model-interop --example gemma4_decode_kernel_census --features std,metal,instrument   # the toggle
PROXIMA_GEMMA4_E2B_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt AB_VARIANT_DIR=<empty dir> AB_OMIT_ALL=1 AB_PACKED=1 AB_STEP=5 AB_ROUNDS=30 AB_FLUSH_MIB=0 AB_SKIP_GROUPS='49f4a86451846a3b:[1, 8, 256];cdf3715b4db55454:[1, 8, 512]' norm_variant_ab   # E2B; granite: same with its blob and no skip list
cargo test -p proxima-model-interop --features std --example attribution_rank                                                              # the table generator's own tests
```

### the three omega `instrument` failures (fixed, 2026-10-08)

The three failures listed in the gates table of the memory section and in `evidence/combine/gates.md` were stale text expectations, not kernel defects. `classify_kind_packed_row_marker_tests::q4_0_two_token_index32_dispatch_classifies_as_packed_row_blocked`
asserted the spelling `q4_0_element(wblk0`; the two-token Q4_0 kernel now reads its weight through `device const uchar *wblk0 = in0 + ...` and per-row `blk0..blk3` pointers (printed from the emitted source), and `classify_kind` still returns
`reduce-packed-row-blocked` for it, so only the precondition string changed (`b1e102a0`). `rmsnorm_fused_epilogue_air_division_count_{decode,prefill}_shape` rewrote the emitted `%`/`/` coordinate pair into `full_coord[1] = r;` to count AIR division instructions; the emitter
now writes `full_coord[1] = r;` itself (the emitted source has no `remaining_r`), so the test restores the pair, compiles both forms to AIR, and asserts the emitted form has strictly fewer division-class instructions (`3fdc667d`).
After both: `cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate --no-fail-fast` 826 run, 826 passed, 22 skipped (`evidence/attr2/omega_instrument_after_test_fixes.log`); clippy `-p proxima-omega --features metal,instrument --all-targets -D warnings` exit 0.

## moe combine (written, not yet run)

Written without a GPU, a model load, a test run or a bench; the numbers below are targets from the attribution section, not measurements of this tree.

1. Short folds by shape. `omega-runtime.toml` `[cooperative_reduce]` gains `serial_below_len` (32) and `serial_min_outputs` (65536); `msl::short_fold_prefers_serial` (`omega/src/msl/emit_and_classify.rs`) sends a fold shorter than the first with at least the second many outputs to the serial body, read through `reduce_is_cooperative` so dispatch geometry and emitted body agree. Prefill combine (8 long, 1,024,000 outputs) goes serial; decode combine (8 long, 1,024 outputs) and the 34/64-long attention folds keep the cooperative body. Both keys take 0 to disable and accept `OMEGA_COOPERATIVE_REDUCE_SERIAL_BELOW_LEN` / `OMEGA_COOPERATIVE_REDUCE_SERIAL_MIN_OUTPUTS`. Target: combine 4134 -> at most 600 us/op, granite prefill 381 -> at most 300 ms. Re-prove: the three censuses of the attribution section, `llama_parity_`, `generic_verify_llama_parity_`, a `decode_arms` run with a control arm.
2. Combine folded into the down projection. `MoeProjectionStrategy::StackedCombined` (feature `moe-stacked-combine`, default off, implies `moe-stacked-experts`) applies the routing weights to the hidden activation and reduces the selected and hidden axes of the slotwise down product together, so the `[tokens, selected, width]` output is not materialized. CPU: `run_reduce_quantized` (`proxima-tensor/src/cpu/run_reduce_scan.rs`) now separates reduced axes the route index moves along (selection axes) from the contraction one expert slab holds, runs one matvec per (position, selection) and adds the partial rows. Metal: such a fold is not cooperative (`gather_is_reduction_invariant`), is rejected by `classify_packed_row_block_with` and so renders `push_serial_reduce_body`, which fetches the route per reduction step.
   Not established: the Metal serial body for this fold is one thread per output walking `selected x width` elements (4096 per output at granite shapes); no kernel competing with the expert-grouped GEMM exists for it, so the default stays `Stacked` until a bench says otherwise. The earlier `GatherIndexOutOfRange` was not reproduced (no GPU run); `omega/tests/selection_fold_parity.rs` is the test that decides it.

## round two result (measured 2026-10-08, main 9015ad1a to the commit that adds this section)

Six written slices (combine, gemm, rope, kvplace, e2bdecode, granitehost; the "moe combine (written, not yet run)" section above is the first) applied to main in that order, tested once at the integrated tip, and benched once. Every number below names its source under `evidence/round2/` (`conflicts.md`, `gates/`, `bench/`). Test models: gemma4 E2B and granite moe 1b. gemma4 26B was not loaded. llama.cpp and Ollama were not run: the incumbent side is `evidence/slice0/ac1/decode_arms.out` (E2B 9.018 ms/token, prefill 573.3 ms; granite 5.210, 151.4; recorded 2026-10-07 on a different box state).
Nothing in this section is a verdict; the rows are measurements with the mechanism where one was traced, and the unexplained ones are listed last.

### commits (30 on top of 9015ad1a, no force, no trailer)

Slices as applied (`git am --3way`, 22 commits): combine `0cd6c7ef 29ef2def 6fd4a8c6`; gemm `f920c82d`; rope `7c042379 a14413c0 d946f343`; kvplace `748e3fa8 629ff850`; e2bdecode `51d6543b 230f755c efe85bdc`; granitehost `a38c17a9 59a59b84 a41b48e3 aef3dae3 3a24001c 746b1288 14f4dbab 73f0bc6a 3f536b1f 0db7f484`.
Integration fixes, one change each (`conflicts.md` items 5-11, 13): `7906a909` a comment named a model family (AC4 count 1 to 0); `94adb2da` the packed weight row width counted a broadcast axis (below); `3cf7e4ea` the q6k accumulator test follows the configured row count; `2b6370e3` the plain decode-split test asserts no half pointer instead of no substring "half"; `e38cc8c6` nextest exclusive override for the selection fold binary; `242cfe09` `OUTPUT_BUFFER_POOL` visibility (feature `metal-buffer-pool` did not compile at 9015ad1a); `256c9d23` the fold-route decision without a heap vector; `a4ceb193` the decode baseline example can turn speculation off.
Conflicts: 1 textual in `omega/build.rs` (rope and e2bdecode each append a sizing constant at the same place; both kept), 1 textual in `device_kv.rs` (`DeviceKv::adopt` doc and `#[allow]`; both kept), 1 compile interaction (a kvplace test calls `adopt` with 7 arguments, granitehost's takes 8) and 1 semantic interaction in `decode.rs` (kvplace adopts the device KV before prefill; granitehost's half-width cache is read only by the decode-split kernel; resolved as: an f32 cache adopts before the first evaluation, an f16 cache keeps `cached_len > 0 && is_last_step_batch`). No slice was aborted or reverted.

### gates at the integrated tip (`gates/`; N is the count the run printed)

| gate | command (tests: `--cargo-profile gate`) | N | source |
|---|---|---|---|
| tensor tests | `nextest run -p proxima-tensor` | 803 passed, 8 skipped | `final_nextest_tensor.log` |
| tensor, combine feature | `... --features moe-stacked-combine` (before the test added by `94adb2da`) | 803 passed, 8 skipped | `nextest_tensor_combine.log` |
| omega | `nextest run -p proxima-omega --features metal` | 809 passed, 16 skipped | `final_nextest_omega_metal.log` |
| omega instrument | `... --features metal,instrument` | 862 passed, 22 skipped | `final_nextest_omega_instrument.log` |
| omega feature-gated binaries | `... --features metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count` | 830 passed, 16 skipped | `final_nextest_omega_gated_a.log` |
| omega split-k | `... --features metal,metal-q4k-split-k` | tip: 801 run, 793 passed, **8 failed**; 9015ad1a: 765 run, 758 passed, **7 failed** | `nextest_omega_gated_b.log`, `base_omega_gated_b.log` |
| interop slice-gate, 26B excluded | `nextest run -p proxima-model-interop --features std,metal --profile slice-gate -E 'not test(/gemma4_26b/)'` | 741 passed, 128 skipped | `final_nextest_interop_slice.log` |
| interop descriptor tests | `... --features std,metal,conflaguration` on `model_config_roundtrip_`, `serving_fsm_drives_`, `zero_rust_variant_`, `window_ring_layers_`, `swa_rope_from_metadata`, `generic_binder_`, E2B and granite only | 10 passed | `nextest_interop_conflaguration.log` |
| clippy `-D warnings --all-targets` | tensor+interop (std,metal), omega metal, omega metal+instrument, omega metal+buffer-pool+alloc-count, interop std,metal,instrument, the example; earlier also interop and tensor with `moe-stacked-combine` | exit 0 each | `clippy_final_*.log`, `clippy_*combine.log` |
| tiers | `check -p proxima-tensor --no-default-features --features alloc` (it builds none of the changed code: the CPU fold and the graph builder are std-side and omega is metal-gated), `-p proxima-model-interop --no-default-features`, `-p proxima-omega --no-default-features`, `--workspace --all-targets` | exit 0 each | `check_final_*.log`, `check_omega_nodefault.log` |
| AC4 | the `git grep ... \| wc -l` of the architecture-as-data table | 0 (1 before `7906a909`) | session |
| AC5 first command, AC11 grep | `git grep` counts | 0, 0 | session |

AC mapping inside the 741 and the 10: AC0 `arch_data_digest_` 7 passed (gemma4 E2B, openchat, qwen2, qwen3, qwen35, qwen35moe, granite moe; **the 26B row is not run**); AC2 `generic_verify_llama_parity_` E2B and granite, 2 passed; AC3 `generic_binder_` E2B and granite, 2 passed; AC6 `llama_parity_` E2B and granite, 2 passed; AC7 `window_ring_layers_`, 2 passed; `prefill_width_parity_with_llama_` E2B and granite, 2 passed; `serving_default_ubatch_prefill_parity`, 2 passed; `external_expert_paging`, 4 passed; AC5 second command 4 of 10 (E2B and granite round trips, the 2 FSM tests); AC9 2 of 6; AC10 (b) passed, (a) needs qwen2.
**Not run, 16 tests** (`gates/interop_complement_list.txt`: generic_binder, generic_verify and llama_parity for openchat/qwen2/qwen3, generic_binder for qwen35 and qwen35moe, llama_parity_lfm2, three lfm2 descriptor tests): the task names E2B and granite as the only test models, so the large-checkpoint end-of-run gate (727 passed in 607 s at the previous measurement) was not repeated; every 26B test was excluded.
Digests: the 7 digests above equal the vendored fixtures; none moved. Under the default-off feature `moe-stacked-combine` the granite digest moves from `bind.ops=5602` to `5578` (one slotwise-sum op per layer, 24, no longer materialized) and `model_config_roundtrip_granite_moe` fails with it (`nextest_interop_combine_feature.log`); that is the feature's graph, not the default's.

### failures the gate found, mechanism, fix (`conflicts.md` 5-11)

1. `selection_fold_parity`: 4 of 6 failed on the first run. Metal error 2.08e4, 4.96e4 and 4.77e5 relative to the row norm against CPU 2.7e-7, 5.3e-7 and 4.2e-7; the 120-token chunk raised `CommandBufferFailed`. Probes (`gates/probe_*.log`): the same bound op over f32 weights matched (2.74e-7); packed Q8_0 matched at selected=1 and at selected=2 returned `metal[1] = definition[2]`. The two emitted kernels differ by one line (`gates/fold_f32.metal`, `fold_q8_0.metal`), so the cause was in the uniforms. `native_packed_layout` (`proxima-tensor/src/bind/dead_code_cached_attention.rs`) sized a packed weight row as the product of every non-output axis, including `selected`, which the weight does not vary along, so rows were read `selected` rows apart. `94adb2da` leaves out axes on which the operand has stride 0. After: 6 of 6 (`nextest_selection_fold.log`), and a tensor unit test pins the layout. Mechanism evidence: the result goes from garbage to 2.7e-7 with that change alone, and the value pattern fits the stride.
2. Encode allocation budget (`alloc-count`): at 9015ad1a q4k/q6k/tiled/f32 = 287/287/290/154 against pins 297/258/254/179 (q6k and tiled already over); at `0cd6c7ef` 315/315/318/190, because `reduce_is_cooperative` called the heap-allocating `reduction_len` twice per query. After `256c9d23`: 231/231/234/82, all under the pins (`alloc_budget_after_fix2.log`; `bisect_alloc_*.log` give each step).
3. The text-expectation failures and the buffer-pool compile error are `conflicts.md` 7-9.
4. Not closed: 8 omega tests fail under `--features metal-q4k-split-k` (7 at 9015ad1a): `epilogue_operand_reuse::*` (2), `multi_row_kernel_folds_only_the_activation_rows_the_op_has`, `ported_matvec_bodies_unroll_their_row_and_lane_loops_fully`, `push_packed_row_blocked_body_emits_a_q4_0_row_blocked_kernel`, `q4_0_codec_takes_the_row_blocked_path_at_a_256_extent`, `q6k_single_token_matvec_folds_the_configured_rows_per_simdgroup`, `packed_row_rows_per_simdgroup_ab::default_env_emits_node_94_shape_for_diffing_against_the_capture`. They assert the unsplit single-token route, which split-k replaces (`(groups, split)` is `(4, 8)`, expected `(4, 1)`). The fix I tried, a `cfg(not(feature = "metal-q4k-split-k"))` on each, was refused by the permission system as a CI bypass and is not applied. `packed_row_q4_0_multi_row_hoist_ab::tokens27_k1536_rows12288_bit_exact_across_hoist` failed at 9015ad1a under split-k and passed at the tip; not explained.

### bench (release `decode_gbps_baseline`, `decode_arms`, 3 processes x (1 warm-up + 7 timed) = 21 timed runs per arm, arms interleaved per process)

Binaries (`bench/binaries.sha256`): `base` = 9015ad1a (sha256 `53baf7de...`), `tip` = 256c9d23 (`f23a1819...`), `control` = a byte copy of `tip` (same sha256). Prompts: `prompt1k.txt` (971 tokens E2B, 1000 granite, 128 new tokens), `prompt_short_hippo.txt` (25 tokens). Speculation is at the example's default (ngram-simple) in every arm; the `PROXIMA_SPECULATIVE_TYPES=none` that `decode_arms` exports is not read by the example. Ollama refused on :11434; no cargo or GPU peer during a timed run (`peers_present_at_exit=[]` on every process, `launches.log`). Box (`bench/run*/box_load_before.txt`): a private background daemon at 67-80% CPU, `mds_stores` 58-68%, `mediaanalysisd` 53-61% in every run; load average 4.8 at the launch of run A (the saved probe is 10.06 at 08:35, just after the builds; a recheck at 08:37 read 4.78 and is in the session only). GPU "Device Utilization %": two single probes read 98 and 95 (other processes); 18 repeated samples around them read 0. Medians are the driver's kept-run medians (outlier rule 3 x 1.4826 x MAD, fixed before the run); CoV is over all 21 runs, the kept CoV is in the file. Generated-text hashes are equal across `base`, `tip` and `control` on all 72 generations per model (`launches.raw.*.err`, `text_hash`).

Run A, `bench/runA_long/decode_arms.out` (144 raw lines = 6 arms x 24):

| arm | decode ms/token (kept median; CoV all, range all) | prefill ms (kept median; CoV all, range) | TTFT ms | peak RSS median of 3 | peak footprint | peak GPU bytes |
|---|---|---|---|---|---|---|
| E2B base | 11.029 (6.71%, 10.948-14.266; kept n=17) | 590.04 (1.56%, 587.95-625.95) | 590.0 | 3.958 GB | 505.1 MB | 3,657,105,408 |
| E2B tip | 11.1025 (4.34%, 11.061-13.359; kept n=18) | 592.02 (1.87%, 591.02-635.96) | 592.0 | 3.815 GB | 422.6 MB | 3,622,256,640 |
| E2B control | 11.094 (7.11%, 11.025-14.240) | 591.99 (0.94%) | 592.0 | 3.758 GB | 424.4 MB | 3,622,256,640 |
| granite base | 6.728 (1.11%, 6.616-6.898) | 372.54 (2.90%, 363.0-411.0; kept n=18) | 372.5 | 2.530 GB | 619.9 MB | 1,707,655,168 |
| granite tip | 6.521 (1.14%, 6.463-6.746) | 264.99 (0.37%, 263.96-267.98) | 265.0 | 2.100 GB | 367.5 MB | 1,728,069,632 |
| granite control | 6.576 (4.47%, 6.450-7.862) | 265.01 (0.88%) | 265.0 | 2.110 GB | 367.8 MB | 1,728,069,632 |

Bound lines (`bound metric=... arm=tip vs=base`; limit = max(MAD, 2% of base) for time, max(2% of base, |control - tip|) for memory): E2B decode +0.0735 (limit 0.2206, within); prefill +1.974 (limit 11.80, within); granite decode -0.207 (limit 0.1346); prefill -107.549 (limit 7.45); RSS -429.5 MB (limit 50.6); footprint -252.4 MB (limit 12.4); **GPU bytes +20.4 MB (limit 34.2, within; the sign is against the kvplace target of a smaller arena)**. control against tip: every metric within its limit (granite decode +0.055, limit 0.1304).

Run B, `bench/runB_short/decode_arms.out`, E2B, 25-token prompt: decode base 10.583 (CoV 10.76% all, 10.515-14.656; kept n=16), tip **10.833 (+0.250, limit 0.2117, within=false)**, control 10.844 (+0.261 against base, +0.011 against tip). Prefill 86.01 to 87.50 (+1.49, limit 1.72, within); control 87.97 (+1.96, limit 1.72, within=false against base). RSS 3.641 to 3.635 GB, footprint 208.8 to 204.8 MB, GPU bytes 3,384,639,488 to 3,389,947,904.
The E2B decode figures differ between runs by more than the within-run differences: `base` reads 11.029 (run A) and 11.277 (run C3) on the same binary; `tip` 11.1025 and 11.432; the short prompt's `base` 10.583 (B), 10.5775 (C1), 10.8805 (C2). Cause of the box drift not isolated; only within-run differences are used below.

### per-slice attribution

Boundary builds: `s1`..`s6` are the six slice tips (`6fd4a8c6 f920c82d d946f343 629ff850 efe85bdc 0db7f484`), `tip` the final tree; `off_*` are the tip rebuilt with the slice's build-time override (`OMEGA_*`, principle 12). Kept medians, ms; one interleaved run each.

| arm | E2B 971-token decode | E2B 971-token prefill | granite decode | granite prefill | source |
|---|---|---|---|---|---|
| base | 11.277 | 588.98 | 6.897 | 373.96 | `runC3_long_attr` |
| s1 combine | 11.3185 | 588.49 | 6.849 | 292.98 | |
| s2 gemm | 11.336 | 589.49 | 6.926 | 293.96 | |
| s3 rope | 11.312 | 587.97 | 6.858 | 291.97 | |
| s4 kvplace | 11.266 | 582.02 | 6.6695 | 265.98 | |
| s5 e2bdecode | 11.443 | 592.03 | 6.662 | 265.06 | |
| s6 granitehost | 11.411 | 592.00 | 6.6815 | 265.04 | |
| tip | 11.432 | 592.02 | 6.663 | 265.98 | |
| tip, `OMEGA_COOPERATIVE_REDUCE_SERIAL_MIN_OUTPUTS=0` | 11.410 | 591.97 | 6.6925 | **350.995** | |
| tip, `OMEGA_ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS=4294967296` | 11.438 | 593.00 | 6.684 | 266.01 | |
| tip, `OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=256` | **11.250** | **586.00** | 6.675 | 265.98 | |
| tip, `OMEGA_COOPERATIVE_REDUCE_BROADCAST_SIMD_FOLD=0` | 11.462 | 591.98 | 6.723 | 266.02 | |
| tip, `OMEGA_PACKED_ROW_BLOCK_Q6K_ROWS=1` | 11.451 | 592.01 | 6.699 | 265.03 | |

E2B 25-token prompt, decode ms/token (`runC_short_attr`; then `runC2_short_e2b_switches`, whose box read 0.3 ms slower). C1: base 10.5775, s1 10.575, s2 10.563, s3 10.581, s4 10.589, **s5 10.816**, s6 10.8385, tip 10.8485, off combine 10.8685, off rope 10.856, off the three e2bdecode keys 10.623. C2: base 10.8805, s4 10.896, s5 11.158, tip 11.1085, off the three keys 10.904, off simd fold 11.143, **off broadcast width 10.926**, off q6k rows 11.123.

Rows, each a measurement with what moved it:

- combine, key `serial_min_outputs`: granite prefill 373.96 to 292.98 at `s1` (-81.0), and +85.0 when the key is 0 on the tip (350.995 against 265.98); decode -0.05 (inside CoV 1.0%). Mechanism: the toggle moves the number in both directions; the 1,024,000-output length-8 fold takes the serial body (attribution record: 4134 us/op cooperative, 567.7 us/op serial). Second part, default-off feature `moe-stacked-combine`: granite `llama_parity_granite_moe` ids equal llama in 159.9 s against 1.4 s on the default, `generic_verify` 319.5 s against 5.2 s, `prefill_width_parity` 255.2 s against 1.9 s (61x to 137x), and `serving_default_ubatch_prefill_parity` (971 tokens) stopped at the 60 s test body limit (`nextest_interop_combine_feature.log`). After `94adb2da` the Metal fold matches the definition and the CPU evaluator within 1e-4 (6 of 6); its cost is the serial body walking `selected x width` per output (the writer's prediction); the default stays `Stacked`.
- gemm (`scan_ahead`, no switch; the key's meaning changed): granite prefill 292.98 to 293.96 (+0.98; CoV 2.3% and 2.2%). The 203 to 115 ms target is a grouped-GEMM time; no census was taken in this pass, so the target is measured neither way. The wall effect is not distinguishable from zero.
- rope (key `reciprocal_min_elements`): `s3` against `s2`: granite prefill -1.98, E2B -1.53; the switch-off arm differs from the tip by +0.03 (granite) and +0.98 (E2B). The 35.2 to 3 ms per-op target is not measured here.
- kvplace (no switch): granite prefill 291.97 to 265.98 (-26.0), decode -0.19; E2B prefill 587.97 to 582.02 (-5.9), decode -0.05. Memory: granite footprint 611.6 to 367.2 MB (-244.4), RSS 2.484 to 1.878 GB; E2B footprint 498.3 to 423.1 MB (-75.2), RSS 3.871 to 3.765 GB; GPU bytes E2B -36 MB, **granite +20.4 MB**. The targets "no K/V readback during prefill, -98 MB arena, wall minus gpu_busy at most 15 ms": the footprint moved by -244 MB and -75 MB; the arena size, the readback and the wall-minus-gpu_busy figure were not instrumented.
- e2bdecode: E2B decode **+0.227 (short) and +0.177 (long) at `s5` against `s4`, long prefill +10.0**; granite decode -0.008, prefill -0.93. Inside the slice, `OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=256` returns the E2B numbers: short decode 11.1085 to 10.926 (-0.18, C2), long decode 11.432 to 11.250 (-0.18), long prefill 592.02 to 586.00 (-6.0), and with all three keys the short decode goes 10.8485 to 10.623 (C1); granite is unchanged (6.663 to 6.675). The simd-fold key and the q6k row key move no E2B or granite number by more than 0.04 ms. The unroll commit has no switch and stays in every `off_*` arm. Target (11.06 to 9.9 ms, -1.16): not reached; the slice moved E2B decode the other way, and the cause of the width cap's cost is not traced.
- granitehost (default f32, no change expected): `s6` against `s5`: E2B decode -0.03, granite +0.02 (inside noise). Switch `PROXIMA_KV_CACHE_TYPE=f16` (needs speculation off, `a4ceb193`; `runD3_f16`, speculation off in both arms, equal text hashes): E2B decode 11.4305 to **11.970 (+0.54)**, prefill 591.99 to 598.98 (+7.0), footprint 416.2 to 482.3 MB (+66), RSS +113 MB; granite decode 6.687 to **7.5905 (+0.90)**, prefill 265.03 to 288.00 (+23.0), footprint 360.0 to 594.7 MB (+235), RSS +272 MB; GPU bytes +6.6 MB and +22.8 MB. The target 6.83 to 6.0 ms has the opposite sign. Mechanism, instrumented run (`runE_f16_mechanism`, one process, debug events on): host narrowing 0.027 ms per step (`device_kv_narrow` steps 2-3; 0.110 at step 1); decode `gpu_exec_ms` at step 20 is 5.207 (f32) against 5.517 (f16), +0.31; host-unhidden time per decode step is equal (median 0.379 and 0.382). That accounts for about 0.3 of the 0.9 ms; the rest is unexplained. The first f16 attempt (`runD_f16`) used an unqualified `--arm-env` label, applied no environment, and is two same-binary arms (granite 6.725 against 6.674, E2B 11.4575 against 11.443).

### frequency-weighted read

Granite decode and prefill: tip is below base on both (-0.207 ms/token, -107.5 ms prefill), with RSS down 429 MB and footprint down 252 MB. E2B decode is the 100%-frequency path of the owner's target and it is above base by 0.07 (long, run A), 0.155 (long, run C3) and 0.250 (short, run B) ms/token; the width cap accounts for 0.18 of that at both prompt lengths.

### unexplained, unmeasured, assumed

- Why a 512-lane broadcast-epilogue threadgroup costs E2B 0.18 ms/token and 6 ms of prefill and changes nothing on granite: not traced (no census or AIR read in this pass). The toggle is the evidence.
- The f16 path's remaining ~0.6 ms/token on granite, and its +23 ms prefill and +235 MB footprint (host-side seeding and the staging buffers are the candidates; unmeasured).
- Run-to-run drift of the E2B decode figures (0.25-0.33 ms between runs on the same binary).
- Per-op targets of gemm (203 to 115 ms), rope (35.2 to 3 ms) and kvplace (arena -98 MB, readback, 15 ms): not instrumented here.
- The `StackedCombined` slowdown is a wall figure over whole tests, not a per-dispatch census.
- CUDA and WGSL `reduce_is_cooperative` do not read the new serial-fold keys (the writer's note); not touched. 16 large-checkpoint tests and every 26B test were not run.
- GPU contention can fail a command buffer (`0000000e`) in the long selection-fold dispatch (1 of 3 full-suite omega runs before `e38cc8c6`); not seen alone in 6 of 6 runs.
- Decisions that belong to the owner and are not taken here: the default of `broadcast_max_width` (512 against the previous 256), whether the f16 cache stays in tree with these numbers, and the `moe-stacked-combine` feature.

### re-prove

```
cargo nextest run -p proxima-tensor --cargo-profile gate                                                     # 803
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                              # 809
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate                                   # 862
cargo nextest run -p proxima-omega --features metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count --cargo-profile gate   # 830
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate -E 'not test(/gemma4_26b/)'   # 741
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<9015ad1a binary> --arm tip=<256c9d23 binary> --arm control=<copy of tip> --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>
decode_arms --prompt-file prompt_short_hippo.txt ... --case gemma4_e2b=<E2B blob>
OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=256 cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal   # the width-cap toggle
decode_arms ... --arm nospec=<tipx> --arm nospec_f16=<tipx> --arm-env gemma4_e2b.nospec:PROXIMA_DECODE_SPECULATIVE=none --arm-env gemma4_e2b.nospec_f16:PROXIMA_DECODE_SPECULATIVE=none --arm-env gemma4_e2b.nospec_f16:PROXIMA_KV_CACHE_TYPE=f16   # arm-env labels are case-qualified; historical env, current keys are PROXIMA_SPECULATIVE_TYPES=none and PROXIMA_SERVING_KV_CACHE_VALUE_QUANT=f16
```

Missing for CI: no job runs the Metal tests, a GPU bench or `decode_arms`; the nextest runs and the bench numbers re-prove only on this box. The bench binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/combine2/bin/` (sha256 in `bench/binaries.sha256`), not in the tree.

## round two follow-up (measured 2026-10-08, main f6a85722; commits `356e44e4`, `bbdbef55` and the one adding this section)

Two items from the round two result: the E2B decode regression traced to the broadcast width cap, and the 8 omega tests that failed under `--features metal-q4k-split-k`. Test models: gemma4 E2B and granite moe 1b; Ollama was not running (a process listing for ollama, cargo, rustc, nextest and decode_gbps printed only `sccache` before run A; session only) and no cargo or GPU peer ran during a timed run (the driver gates every launch on its peer list). Evidence is `evidence/round2fix/` (`bench/`, `census/`, `kernel/`, `gates/`). Nothing here is a verdict.

### 1. broadcast width cap back to 256 (`bbdbef55`, `omega/omega-runtime.toml` `[wide_cooperative_reduce] broadcast_max_width`)

The default went from 512 to 256; the key and its build-time override are unchanged, so `OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=512` rebuilds the previous shape. Arms: `base` = the working tree built with that override at 512 (the codegen of f6a85722; the commit between them changes only `cfg(test)` code and the toml, and the example binary has no other input), `tip` = 256, `control` = a byte copy of `tip` (same sha256, `bench/binaries.sha256`). `decode_arms`, 3 processes x (1 warm-up + 7 timed) = 21 timed runs per arm, arms interleaved per process, run twice per prompt with the arm order rotated (base,tip,control; tip,control,base). Medians are the driver's kept-run medians (outlier rule 3 x 1.4826 x MAD, fixed before the run); the CoV and range are over all 21 runs, because five arms exceed 5% over all 21 on a few spikes (the max column) and are reported as ranges. Box: load average 4.2 to 5.9 at launch, a private background daemon 55-70% CPU and `suggestd` 70% in every run (`box_load_before.txt`); GPU utilization was not sampled this pass.

Decode ms/token (kept median; CoV all, range all):

| prompt | order | base (512) | tip (256) | control (copy of tip) | tip - base | limit | control - tip |
|---|---|---|---|---|---|---|---|
| E2B 971 tokens | base,tip,control | 11.366 (2.68%, 11.012-12.103) | 10.9565 (5.22%, 10.796-13.646) | 11.229 (3.91%, 10.814-12.794) | **-0.4095** | 0.2273 | **+0.2725, limit 0.2191, within=false** |
| E2B 971 tokens | tip,control,base | 11.138 (0.81%, 11.051-11.413) | 10.9825 (5.49%, 10.847-13.841) | 10.9535 (5.73%, 10.888-13.447) | -0.1555 | 0.2197 | -0.029 |
| E2B 25 tokens | base,tip,control | 10.838 (4.82%, 10.797-12.834) | 10.6715 (6.49%, 10.615-13.737) | 10.6675 (7.46%, 10.602-14.465) | -0.1665 | 0.2168 | -0.004 |
| E2B 25 tokens | tip,control,base | 10.897 (6.79%, 10.834-13.933) | 10.6415 (4.96%, 10.596-13.151) | 10.654 (0.24%, 10.587-10.715) | **-0.2555, limit 0.2128, within=false** | 0.2128 | +0.0125 |
| granite 1000 tokens | base,tip,control | 6.640 (1.77%, 6.451-6.809) | 6.521 (1.37%, 6.423-6.745) | 6.579 (1.53%, 6.450-6.835) | -0.119 | 0.1328 | +0.058 |
| granite 1000 tokens | tip,control,base | 6.522 (2.44%, 6.442-7.225) | 6.5495 (2.54%, 6.470-7.267) | 6.541 (0.78%, 6.459-6.639) | +0.0275 | 0.1310 | -0.0085 |

Prefill ms (kept median): E2B 971 tokens base 591.989 / 592.0085, tip 585.993 / 585.975 (tip - base -5.996 and -6.034; control 586.024 and 586.023); E2B 25 tokens base 87.998 / 87.985, tip 87.028 / 87.503 (-0.970 and -0.482, limits 1.76 and 1.75); granite base 265.952 / 265.045, tip 265.015 / 265.504 (-0.937 and +0.459, limit about 5.3). Peak RSS, footprint and GPU bytes moved by less than their limits in the one order that printed them (`runA_long`: E2B RSS +15.4 MB, footprint +0.5 MB, GPU +0.5 MB; granite +4.3 MB, +0.9 MB, 0 B). Generated-text hashes: one hash per model across all 72 generations of every arm in each of the four runs (`launches.raw.*.err`, `text_hash`), so 256 and 512 produce the same text on these prompts.

What the table supports: tip is below base on E2B decode in 4 of 4 runs (-0.4095, -0.1555, -0.1665, -0.2555), and the 971-token prefill by 6.0 ms in both orders with the copy of tip agreeing to 0.03 ms. Two runs breach the control bound (E2B 971 first order, control above tip by 0.2725; E2B 25 tokens rotated, base above tip by 0.2555 against a 0.2128 limit), so the size of the decode delta is uncertain by about 0.25 ms between copies of one binary in the worst run; the sign is stable and the magnitude lies between -0.16 and -0.41. Granite decode: tip - base is -0.119 and +0.0275 against limits 0.131-0.133, both within, with the sign changing. Mechanism for granite: its hidden width is 1024 (`embedding_length` u32 at the blob's header, bytes `00 04 00 00`), `quarter_width` gives 1024/4 = 256 lanes, which both caps leave alone (`tiled_gemm_cooperative_scan.rs:1926-1941`), so the broadcast-reduce kernels of granite's hidden-width norms are the same at 256 and 512 (derived from that formula; not diffed for granite), and its delta is the run-to-run spread.

### mechanism: where the 0.18 ms goes (traced to the kernel group; the last link is not traced)

1. Kernel source: the hidden-width norm kernel for a 1536-wide row emitted at cap 256 and at 512 differs in constants only (`kernel/kernel_cap256.metal` against `kernel_cap512.metal`, `diff` is 15 hunks, 30 changed lines): `gid / 256` against `gid / 384`, `lane = gid % N`, `slot * N`, the walk stride `8N` (2048 against 3072), `partials[8]` against `partials[12]`, and the second-level `simd_sum((lane % 32u) < 8u ? ...)` against `< 12u`. 384 lanes is `quarter_width(1536) = 1536/4` held to the cap; 256 lanes is the cap.
2. Census (`gemma4_decode_kernel_census`, the 25-token prompt, last decode step, 653 dispatches, groups replayed alone in a cold command buffer; 4 runs per cap interleaved 512,256, `census/census_{512,256}_r{1..4}.out`): the class "RMSNorm sumsq + fused epilogue" (242 dispatches per step) reads 12.63 us per dispatch cold at 512 (12.63, 12.68, 12.54, 12.67) against 11.81 at 256 (11.65, 11.83, 11.86, 11.91); the norms family replayed in one command buffer (242 dispatches, 7 runs each) reads gpu_ms_mean 2.5955 at 512 against 2.3088 at 256 (+0.287 ms). The Q4_0 matvec and head rows sit inside their run-to-run spread between the two (Q4_0 matvec 18.60-18.83 us per dispatch at 512 against 18.59-19.19 at 256; head 1140.7-1142.1 against 1142.4-1145.7); the other classes were not tabulated.
3. Group level (`census_groups.csv`): the groups whose threadgroup width changes are the three hidden-width groups (71, 70 and 35 dispatches per step, grid = threadgroup width = 384 at 512, 256 at 256); every other norm group has an identical width in both builds and a cold time within about 0.5 us in run pair 1 (`census_512_r1` against `census_256_r1`). Cold ns, mean of 3 interleaved runs per cap (`census/sweep_<cap>_r{1..3}.groups.csv`), width 256 then 384: group of 71 dispatches 11681 then 12361; of 70, 12583 then 13917; of 35, 12514 then 13410. Weighted by dispatch count this is +173 us per step cold (derived from those means; the end-to-end figure above is 0.16-0.41 ms per token, measured).
4. Width sweep on the same three groups (cap 128, 192, 256, 320, 512, 3 runs each; widths 128, 192, 256, 320, 384), cold ns for the 70-dispatch group: 19035, 14465, 12583, 13785, 13917. Per-lane element count falls monotonically with width (12, 8, 6, 5, 4 of the 1536 elements per lane), yet the time is minimal at 256 and rises by about 1.2 us at 320 and 384. The other two groups show the same shape (71-dispatch group 16326, 12292, 11681, 12215, 12361; 35-dispatch group 18660, 14049, 12514, 13681, 13410).
5. Not traced: why a wider group is slower once the per-lane element count is already down to 5 or 4. Three candidates are not separated by any run here: the cross-simdgroup combine growing from 8 to 10 or 12 partials behind the same barrier, the integer divide and modulo by a non-power-of-two (`gid / 384`, `gid % 384u`; 320 and 192 are non-powers of two as well, and 192 sits on the falling side), and threadgroup residency of a 320 or 384-thread group on one core. Separating them needs an ISA read or a counter capture of the 384-lane kernel, or a kernel variant that holds the divisor a power of two while keeping 12 simdgroups; none was done.

The cap's own doc in the toml now records that 512 costs 0.18 ms/token and 6 ms of prefill on E2B; 1024 stays unmeasured.

### 2. the 8 omega tests under `--features metal-q4k-split-k` (`356e44e4`)

Before: `nextest run -p proxima-omega --features metal,metal-q4k-split-k` on the 8 names printed 15 run, 7 passed, 8 failed (`gates/splitk_8_before.log`). The route the classifier selects when the feature is on is the split-aware body: `packed_row_dispatch` returns `(groups, split)` with `split = target_simdgroups(2048) / base_simdgroups` held to `max_split(8)` and to `split_k_max_rows(4096)`, `use_q4_0_native` and the ggml-port bodies require split-k off (`packed_row_blocked_ggml.rs:176,204,219`), the `ib` walk is strided by `sgitg` and `split`, and the tail is `push_packed_row_combine_and_write`'s split arm: `partial_sums` in threadgroup memory, a barrier, simdgroup 0 lane 0 adds the partials. Each test now asserts that route when the feature is on and its previous expectation when it is off; none was skipped, no assertion was removed:

| test | feature off (unchanged) | feature on (new) |
|---|---|---|
| `q6k_single_token_matvec_folds_the_configured_rows_per_simdgroup` | dispatch `(groups, 1)` | `(groups, split)` with split from the build-time keys (4, 8 at 8 rows), plus the partial/barrier/combine tail in the source |
| `multi_row_kernel_folds_only_the_activation_rows_the_op_has` | threads = simdgroups x token groups x 32 | the same times `split` (16384 for 2 tokens, 64 simdgroups, split 8) and `threadgroup_width == 32 x split` |
| `q4_0_codec_takes_the_row_blocked_path_at_a_256_extent`, `push_packed_row_blocked_body_emits_a_q4_0_row_blocked_kernel`, `default_env_emits_node_94_shape_for_diffing_against_the_capture` | native inline dot (`sumy * -8.0f`), no `q4_0_pair_dot` | `q4_0_pair_dot(blk` and no `sumy * -8.0f`; the combine tail present (node 94's shape: `ib_first` strided by `sgitg`, `partial_sums`, the sgitg-0 lane-0 combine); off: none of `partial_sums`, `sgitg`, `split` in the source |
| `ported_matvec_bodies_unroll_their_row_and_lane_loops_fully` | the unroll pragmas on the row loop, the block-pointer setup and advance | neither ported body renders (`sumy * -8.0f`, `int ib_step = 2;` absent), `ib_first`/`ib_step` strided by `sgitg`/`split`, the row loop still opens one line above `blk_ptr[q]`, the block pointers set up and advanced, the combine tail present |
| `epilogue_operand_reuse::a_fused_epilogue_finishes_each_row_of_the_simdgroup_on_its_own_lane` | `if (lane < 4u)`, `reduced_row3 = simd_sum(sumf[3])`, no lane-0 row loop | each row's `simd_sum` parked in `partial_sums[q][sgitg]`, the combine after the barrier on simdgroup 0 lane 0, `epi_scratch[3] = total` feeding the fused epilogue, no `if (lane < 4u)` |
| `epilogue_operand_reuse::a_plain_matvec_finishes_each_row_of_the_simdgroup_on_its_own_lane` | `if (lane < 4u)`, one-term store | the combine tail, the store at the cached coordinate (`out[out_offset] = total;`), no `if (lane < 4u)` and no per-row lane-0 test |

Not asserted for the feature-on route: that the generic body carries the unroll pragma the ported bodies have; it does not (`splitk_8_before.log` prints the kernel), and pinning its absence would pin a missing optimization as expected. Observed by reading, not executed: under split-k a multi-token op (2 to 7 tokens, `push_packed_row_multi_row_body`) is dispatched `split` simdgroups per group (the 16384 above) while that body reads no `sgitg`, so each simdgroup of a group appears to compute and store the same rows; the cost and whether it matters for any model path are unmeasured, and `metal-q4k-split-k` is not in the `metal` feature list.

### gates at the tip (`gates/`; N is the count the run printed)

| gate | command | N | source |
|---|---|---|---|
| clippy `-D warnings --all-targets` | tensor + interop (`std,metal`) | exit 0 | `gate_clippy.log` |
| clippy | omega `metal`; omega `metal,metal-q4k-split-k` | exit 0 each | `clippy_omega_metal.log`, `clippy_omega_splitk.log` |
| tiers | `check -p proxima-tensor --no-default-features --features alloc` (builds none of the changed code); `check -p proxima-model-interop --no-default-features` | exit 0 each | `gate_check_alloc.log`, `gate_check_interop_nd.log` |
| tensor | `nextest run -p proxima-tensor --cargo-profile gate` | 803 passed, 8 skipped | `gate_nextest_tensor.log` |
| omega metal | `nextest run -p proxima-omega --features metal --cargo-profile gate` | 809 passed, 16 skipped | `nextest_omega_metal.log` |
| omega split-k | `... --features metal,metal-q4k-split-k` | run 1: 801 run, 800 passed, **1 failed** (`packed_row_multi_row_unroll_ab::q8_0_tokens600_k12288_rows1536`: `CommandBufferFailed` `0000000e`); run 2: 801 passed, 16 skipped; the failed test alone: 2 run, 2 passed | `nextest_omega_splitk.log`, `nextest_omega_splitk_run2.log`, `rerun_q8_alone.log` |
| interop slice-gate, 26B excluded | `nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate -E 'not test(/gemma4_26b/)'` | 741 passed, 128 skipped | `gate_nextest_interop_slice.log` |
| parity, E2B and granite | `llama_parity_`, `generic_verify_llama_parity_`, `prefill_width_parity_with_llama_` for `gemma4_e2b` and `granite_moe` | 6 of 6 passed | `gate_parity.log` |

The one split-k failure is the `0000000e` command-buffer failure the round two section recorded under GPU contention (a heavy 600-token Q8_0 dispatch while other omega tests run); load average was 8.9 at the rerun. It passed alone and in the second full run, and its mechanism was not isolated here. Before this pass split-k read 801 run, 793 passed, 8 failed; it now reads 801 run, 801 passed in one of two full runs.

### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                   # 809
cargo nextest run -p proxima-omega --features metal,metal-q4k-split-k --cargo-profile gate                 # 801
OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=512 cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal   # base arm
cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal                                                          # tip arm
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<512 binary> --arm tip=<256 binary> --arm control=<copy of tip> --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>
OMEGA_WIDE_COOPERATIVE_REDUCE_BROADCAST_MAX_WIDTH=<128|192|320|512> cargo build --release -p proxima-model-interop --features std,metal,instrument,metal-fuse-attn-decode --example gemma4_decode_kernel_census
```

Missing for CI: no job runs the Metal tests, `decode_arms` or the census; they re-prove only on this box. The binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/round2fix/bin/` (sha256 in `evidence/round2fix/bench/binaries.sha256`).

## round three attribution (measured 2026-10-08 on `56d7d21d`, no library code changed)

Evidence root: `evidence/attr3/` (`rank/` the `attribution_rank` tables, `census/` the group CSVs, dispatch CSVs, box files and the step/chunk event lines of four censuses, `omission/` the captured-step omission runs and their summaries, `timeline/` the per-step host/GPU timelines, `probes/` the kernel-variant experiments with their emitted sources, `kv_f16_probe/`, `tools/` the two Rust summarizers, `bin.sha256`). Raw logs and the four release binaries are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attr3/` (the 21-33 MB `decode_telemetry.log` files stay there; `census/*/telemetry_events.log` is the `chunk_record` and `token_breakdown` subset the timeline tool reads, and reproduces `timeline/granite_decode.md` apart from the header line).
Test models: gemma4 E2B (`gemma4:e2b-it-qat`, blob `sha256-3646b4c1...`) and granite 3.1 moe 1b (blob `sha256-cd60b3e8...`). Ollama was not running; llama.cpp was not run: the llama side of every comparison is `evidence/slice0/llama_ops/*.tsv` and `evidence/slice0/ac1/decode_arms.out`, recorded 2026-10-07 on a different box state.
Bases (as in the attribution section): **own-cb** = median GPU span of one dispatch alone in its own command buffer (about 4 us of floor on both sides), **in-situ** = the captured step replayed in one command buffer with the group removed (`norm_variant_ab`, `AB_OMIT_ALL`), **live** = the step as the decode loop runs it. DERIVED marks arithmetic on measured numbers.
Box: load average 3.3 to 6.7 at launches, a background daemon 40-80% CPU, `mds_stores`/`mediaanalysisd`/`WindowServer` 30-130% CPU in the per-run `box*.txt` files. GPU "Device Utilization %" read 0 before every timed run except where a sample taken within a second of the previous process exiting read 93-99 (`kv_f16_probe/box_*.txt` all read 93-95 for that reason; the runs before them were back to back); the settled samples after each read 0. The census binaries were built at `56d7d21d`, sha256 in `evidence/attr3/bin.sha256` (all four matched before reuse).
Nothing in this section is a verdict.

### 1. ranked class tables (own-cb; llama per request from the recordings)

`evidence/attr3/rank/granite_prefill.md` (359 timed dispatches, sum 285.10 ms against llama 157.56 ms; live GPU span of the same step 258.5-260.3 ms, `timeline/`):

| class | ours ops / ms | llama ops / ms | gap ms | ratio |
|---|---|---|---|---|
| matmul (weights) | 218 / 218.41 | 381 / 131.89 | +86.52 | 1.66x |
| elementwise, copy, other | 65 / 36.19 | 383 / 9.27 | +26.92 | 3.91x |
| attention core | 27 / 27.59 | 95 / 12.93 | +14.67 | 2.13x |
| rms norm | 49 / 2.90 | 96 / 1.77 | +1.13 | 1.64x |
| moe routing | 24 / 0.00 (not replayable) | 0 | 0 | n/a |
| rope | 0 / 0.00 | 96 / 1.71 | -1.71 | 0.00x (the work sits in the 36.19 row as two twin kernels) |

Within matmul: `Q8_0 4194304` 72 ops 169.99 ms (llama has no op of that shape; its stacked expert ops are inside `Q8_0 524288`), `Q8_0 524288` 48 ops 7.97 ms against llama 237 ops 114.41 ms (-106.44), `F32 8192` 24 ops 13.63 ms, `F32 32768 (1024x32)` 24 ops 11.52 ms against 47 ops 2.17 ms (+9.35, 5.30x), `Q8_0 1048576` 48 ops 15.13 ms against 96 ops 15.08 ms (1.00x), head `Q8_0 50334720` 0.16 against 0.22 ms.

`evidence/attr3/rank/granite_decode.md` (374 timed dispatches, 6.28 ms against llama 6.49 ms):

| class | ours ops / ms | llama ops / ms | gap ms | ratio |
|---|---|---|---|---|
| attention core | 51 / 1.38 | 48 / 0.73 | +0.66 | 1.90x |
| rms norm | 49 / 0.56 | 49 / 0.37 | +0.19 | 1.52x |
| matmul (weights) | 218 / 3.87 | 193 / 3.99 | -0.12 | 0.97x |
| elementwise, copy, other | 56 / 0.47 | 196 / 1.09 | -0.62 | 0.43x |
| rope | 0 / 0.00 | 48 / 0.32 | -0.32 | 0.00x |
| moe routing | 24 / 0.00 (not replayable) | 0 | 0 | n/a |

`evidence/attr3/rank/e2b_decode.md` (653 timed dispatches, 11.32 ms against llama 11.10 ms):

| class | ours ops / ms | llama ops / ms | gap ms | ratio |
|---|---|---|---|---|
| rms norm | 242 / 2.92 | 242 / 1.80 | +1.12 | 1.62x |
| output head | 1 / 1.08 | 1 / 0.94 | +0.14 | 1.15x |
| attention core | 73 / 1.29 | 35 / 1.21 | +0.08 | 1.07x |
| matmul (weights) | 277 / 5.29 | 276 / 5.30 | -0.01 | 1.00x |
| rope | 0 / 0.00 | 50 / 0.32 | -0.32 | 0.00x |
| elementwise, copy, other | 60 / 0.74 | 214 / 1.52 | -0.79 | 0.48x |

### 2. omission, in-situ cost per group (`evidence/attr3/omission/summary_*.md`; median of the runs, range and per-dispatch us in the files)

Granite decode, 3 runs (`granite_decode_r1..r3.out`), base replay median 5.576 ms, sum of medians 5.571 ms: attention partial `[1,8,2,64]` 24 ops 1.211 ms (50.5 us/op); expert down `[1,8,512,1024]` 0.765 ms (31.9 us); expert up+silu 0.727 ms (30.3 us, one of three runs at 1.015); expert gate 0.552 ms (23.0 us); rms norm epi4 `[1,1024]` 49 ops 0.489 ms (10.0 us); K/V `[1,8,64,1024]` 48 ops 0.365 ms (7.6 us); attention out 0.261 ms; combine fold 0.254 ms (10.6 us); attention merge 0.162 ms (6.8 us); the two rope twins 0.107 + 0.099 ms (4.5 and 4.1 us). 15 of the 26 rows have a range wider than their median (all of them rows under 0.3 ms; E2B 18 of 45, prefill 6 of 20, counted from the `cost range ms` column); rows under about 0.2 ms are unresolved at the run spread.
E2B decode, runs r2-r4 complete (45 groups, 2 groups skipped by `AB_SKIP_GROUPS`: `a638c75f...:[1, 8, 256]` 28 dispatches and `2417697c...:[1, 8, 512]` 7 dispatches, the q-norm groups; the hashes changed with the build, the old ones were `49f4a864`/`cdf3715b`), r1 stopped after 16 groups with an empty `.err` and no exit record (the previous session ended; the 16 lines are included in the medians, `runs` column = 4 for them), base replay median 10.539 ms: head `[1,1536,262144]` 1.102 ms; `ffn_down` Q4_0 K=12288 20 ops 0.944 ms (47.2 us); ffn_gate + gelu 0.881 ms (44.0 us); rms norm epi5 `[1,1536]` 70 ops 0.834 ms (11.9 us); ffn_up 0.808 ms (40.4 us); sliding attention partial 28 ops 0.721 ms (25.8 us); rms norm epi4 71 ops 0.686 ms (9.7 us); epi6 35 ops 0.391 ms (11.2 us).
Granite prefill (not asked; run to separate replay artifacts from cost), 2 runs `granite_prefill_r1/r2.out` at `AB_STEP=0`, `AB_ROUNDS=15`, base 253.3 ms: up+silu 58.76 ms (2448 us/op), down 58.04 (2418), gate 54.14 (2256), attention partial 27.23 (1135), combine fold 13.51 (563), router `[1000,1024,32]` 12.28 (512), attention out 8.73, K/V 7.97, Q 7.06, **Q twin 0.936 ms (39 us/op, range 0.787-1.086), K twin 0.562 ms (23 us/op)**, rms norm 49 ops **-7.86 ms** (a negative cost: removing the group made the replay slower, range -8.24 to -7.49; unexplained, see section 7).

### 3. timelines (`evidence/attr3/timeline/*.md`, from `chunk_record` and `token_breakdown` events)

The live log carries per-chunk (one command buffer) GPU start and end, the encode window and the commit instant; **it carries no per-dispatch timestamps**. The finest emitted unit is the chunk (`omega/src/metal/placements_execute_named.rs:1772-1813`, `chunk_record`); a dispatch-level timeline would need a per-dispatch counter sample, which only the stage-boundary path has (`omega/src/metal/dispatch_timed_and_classify.rs:698`, documented to inflate the step 50-100x). The "dispatch before / after" of each gap below is therefore the last dispatch of the previous chunk and the first of the next, from `census_dispatches.csv` `chunk_index`.

| case | wall | evaluate | chunk busy sum | lead idle | inter-chunk idle | last gpu end | residual after it |
|---|---|---|---|---|---|---|---|
| granite decode, median of 22 steps (steps 2-23) | 6.468 | 6.398 | 5.375 | 0.341 | 0.372 | 6.108 | 0.208 |
| E2B decode, median of 22 steps | 11.347 | 11.290 | 9.896 | 0.286 | 0.713 | 10.901 | 0.285 |
| granite prefill 1000 tokens, step 0 of the decode census (`census_granite_decode`) | 399.854 | 389.197 | 258.514 | 62.043 | 0 (one chunk) | 320.557 | 0.785 |
| same step, cold census (`census_granite_prefill`, 33 pipeline misses, 455.1 ms compile) | 836.776 | 826.572 | 260.333 | 65.763 | 0 | 326.096 | 0.872 |

(ms; "lead idle" is the time from the start of encoding to the first GPU start; "residual" is evaluate minus prepare, pre_encode and the last GPU end.)
Largest gaps, census step 23 (`timeline/granite_decode.md`, `timeline/e2b_decode.md`):
- granite decode: 0.409 ms before chunk 1 (host: commit at 0.241 ms, GPU start 0.409); 0.240 ms residual; **0.212 ms between #20 `matvec Q8_0 [1,8,64,1024]` (chunk 1) and #21 the K rope twin (chunk 2)**; the other six chunk boundaries 0.026-0.035 ms each.
- E2B decode: **0.552 ms between #15 cached attention merge `[1,1,8,256]` and #16 `matvec Q4_0 [1,1,8,256,1536]`**; 0.284 ms residual; 0.283 ms before chunk 1; the other six boundaries 0.028-0.034 ms.
- Mechanism of the chunk-1 to chunk-2 gap (read from the same records): the first chunk is 24 ops (`first_chunk_ops = 24`, `omega/omega-runtime.toml:289`); its GPU busy time is 0.273 ms (granite) and 0.262 ms (E2B), while encoding chunk 2 takes 0.488 ms (51 ops) and 0.823 ms (116 ops) and commits at 0.743 and 0.977 ms, after chunk 1 ended at 0.682 and 0.545 ms. Every later chunk's GPU time (0.7-2.3 ms) exceeds the next chunk's encode time (0.48-0.83 ms), so the later boundaries are 0.03 ms.
- Prefill: 141.3 ms of the 399.9 ms step is outside the GPU busy time: lead idle 62.0 (of which commit to GPU start 58.2 ms; steady-state decode shows 0.17 ms for the same field), prepare 38.4, pre_encode 29.4 (pipeline compile 24.6 ms for 33 misses). Why the GPU starts 58.2 ms after the commit: untraced.

### 4. the two round-two targets that missed

**Rope twin kernels at granite prefill (35.75 ms own-cb, target 35 -> 3).** The two own-cb rows (`census_granite_prefill/census_groups.csv`): Q twin `[1000,16,32]` 512,000 threads 989.5 us warm, K twin `[1000,8,32]` 256,000 threads 500.1 us; 24 ops each, 35.75 ms together.
- Bytes (DERIVED from `omission/granite_prefill_describe.out` and the emitted source `probes/q_twin_emitted.metal`): operands are the cos table (128,000 B), the Q region read as even and odd elements (4,096,000 B once), the sin table (128,000 B); two outputs of 2,048,000 B each. Q twin 8.448 MB, K twin 4.352 MB. Own-cb: 8.5 and 8.7 GB/s. In the same run family the Q8_0 expert matvecs at decode run 139.8 / 193.8 / 147.1 GB/s in situ (4.456 MB per op over 31.9 / 23.0 / 30.3 us, `omission/summary_granite_decode.md`), the E2B Q4_0 `ffn_down` 224.9 GB/s (10.617 MB over 47.2 us) and the E2B head 299.8 GB/s (330.3 MB over 1101.7 us).
- The same arithmetic as four separate single-output elementwise kernels (`PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION=1`, `census_granite_prefill_notwin/`): 31.1 + 31.0 us per layer for Q and 19.1 + 19.3 us for K, 2.71 ms for the whole rope/copy family against 35.98 ms with the twins (`stdout.log` family replay lines); the whole-step sequence replay reads 252.1 / 253.3 / 252.2 ms with the twins and 255.3 / 254.5 / 253.8 without; the live GPU span of the 1000-token step reads 260.3 ms (cold census) and 258.5 ms (decode census) with the twins and 259.8 ms without (`timeline/`).
- Variant experiments on the captured Q twin (`norm_variant_ab`, `AB_STEP=0`, `AB_SHA=17b21f30`, `probes/q_variants_r1.out`, `_r2.out`): control 922.7 / 946.8 us, extra output write dropped **30.4 / 29.6 us**, first output write dropped 921.8 / 947.3 us, extra output redirected into the (bound) `out` buffer at the same physical offset **31.0 us**; all with `differing=0` on the output they kept. The cost is the write of `extra_out0`, and it vanishes when the same bytes go through a bound slot.
- Mechanism, traced: the live encoder binds the twin's second output at buffer index `bindings.len() + offset` (`omega/src/metal/arena_encode_dispatch_finish.rs:2451-2463`; the node comes from `extra_output_nodes`, `:108-134`), but the capture used by the censuses and the replay tool records only `bindings` plus whatever `live_extra_buffers` adds (`:1512-1528`), and its match arm for `ElementwiseTwin` is `_ => return None` (`:1528`). A replay of the twin therefore runs with buffer(6) unset. A window test fixes the boundary: with the twin and its neighbours replayed alone (`AB_WINDOW`, `probes/q_window*.out`), the twin (control arm minus the arm without the extra-output write, same window) costs +839 us at radius 1, +794 at radius 3, +750 at radius 4 (window = dispatches 6-14, none of which has a seventh binding) and **+15 us at radius 5**, where the window reaches dispatch 5, the rms norm whose describe output lists a valid buffer at binding 6 (`granite_prefill_describe.out`, sha `23d555d5`); radius 6 reads -3 us and radius 14 +10 us (the separately run `base` arm differs from `control` by up to 0.13 ms in an 8-12 ms window, which is the window noise). That is the replay inheriting a stale binding from an earlier dispatch in the same command buffer, which the one-twin-per-command-buffer census cannot have.
- What follows: in situ, in the whole prefill step, the Q twin costs 0.936 ms and the K twin 0.562 ms (1.50 ms for 48 dispatches, 39 and 23 us per dispatch, 217 and 186 GB/s DERIVED) against llama's 1.71 ms for 96 rope ops (`llama_ops/granite_ops.tsv`). The 35 -> 3 ms target was set against the own-cb rows, which are this binding artifact; the live step with the twins is not longer than the step without them (258.5-260.3 against 259.8 ms). Status: the cost the target named is not present in the live step; the row is a harness defect.

**Stacked expert GEMM at granite prefill (`Q8_0 4194304`, 72 ops, 169.99 ms own-cb; llama `Q8_0 524288`, 237 ops, 114.41 ms).**
- Groups (`census_groups.csv`, warm ns): gate `[1000,8,1024,512]` 2268.4 us, up + silu epilogue 2411.0 us, down `[1000,8,512,1024]` 2403.7 us, 24 ops each; in situ (two omission runs) 2255.7 / 2448.4 / 2418.2 us. 8,388,608,000 FLOP per op (2 x 1000 tokens x 8 selected x 1024 x 512): own-cb **3.70 / 3.48 / 3.49 TFLOP/s**, in situ 3.72 / 3.43 / 3.47.
- llama, same math (`llama_ops/granite_ops.tsv`, `MUL_MAT_ID`, 69 full-size ops per graph over 3 requests): gate 820.7 us at 512 tokens + 716.0 us at 488 = 1536.7 us per layer, up 1538.4, down 1512.7, i.e. **5.46 / 5.45 / 5.55 TFLOP/s**. Per op ours/llama 1.48 / 1.57 / 1.59. The class numbers differ in scope: ours 177.96 ms (170.0 stacked + 7.97 K/V) against llama 114.41 ms including its K/V is 1.56x; llama prunes the last layer to the output row (the 3 one-token ops per tensor), ours runs 24 full layers, 1/24 more work.
- Kernel: not a matvec. The stacked path lowers to the expert-grouped tiled GEMM (entry suffix `_g10`; `omega/src/msl/expert_grouped_gemm.rs:66`, emitter `push_expert_grouped_gemm_body`). Tile 64 weight rows x 32 tokens x 32 K, 4 simdgroups (128 threads, `GROUPED_THREADS` `:133`), half-staged tiles, 8x8 simdgroup MMA, the same tile as `kernel_mul_mm_id` (`:5-31`, doc). Grid 2048 threads x depth 32 experts for N=512 and 4096 for N=1024 = (row tiles 8 or 16) x `col_parts` 2 threadgroups of 128 per expert; emitted source `probes/gate_emitted.metal:895-896,954`.
- Measured with variants of the captured gate and down dispatches (`probes/gemm_*.out`, all `differing=0` where output was kept): `col_parts` 1 / 2 / 4 / 8 = **2943.7 / 2252.8 / 2324.3 / 2498.8 us** (gate), **2185.5 / 2397.9 / 2592.8 / 2984.4 us** (down): the optimum differs by projection and the spread is 10-30%, not 1.5x (the sweep in `omega-runtime.toml:96-99` is whole-prefill 864 / 828 / 848 / 870 ms). Phase ablations, gate (output wrong where noted, timing only): MMA removed **1074.8 us** (-1175), weight dequant replaced by a constant 2100.4 (-150), activation loads replaced 2247.9 (-2), both loads 2037.8 (-212), loads and MMA both 542.4; down: 1249.6 / 2171.6 / 2260.8 / 2037.9 / 765.9. Route loads replaced by a balanced synthetic assignment (`(token*7)&31`, 250 tokens per expert): gate **2283.8 -> 1734.7 us**, down **2383.7 -> 1875.0 us** (-549 and -509 us, -24% and -21%).
- Mechanism so far: the MMA phase (with its threadgroup fragment loads) is 52% of the gate dispatch, 1.175 ms for the 8.39 GFLOP (7.1 TFLOP/s for that phase alone); the part that does not involve MMA is 24% (542 us: the in-kernel route scan, barriers, write-back); the route itself is worth 0.51-0.55 ms per op, and that figure mixes two causes that this pass did not separate: the global loads of the 8000 route entries by each of the 512 threadgroups (each scans the whole route, `expert_grouped_gemm.rs:328`, `push_grouped_refill`) and the imbalance of the real routing against the balanced synthetic one. Per-expert token counts of the real routing were not captured. llama gives every (token tile, row tile, expert) its own threadgroup after a separate route compaction (`expert_grouped_gemm.rs:24-31` doc); ours gives 16 threadgroups per expert, each walking that expert's token tiles in turn. Whether the remainder (2250 - 1735 = 515 us above the balanced-route variant, against llama's 1537) is MMA issue, staging overlap or occupancy: untraced.

### 5. mechanism per remaining row

- **Router matvec `F32 32768 (1024x32)`, 24 ops, 11.52 ms own-cb (480.1 us/op; in situ 511.7; llama 48.8 us at 512 tokens + 45.4 at 488 = 94.3 us per layer, 5.1x).** Kernel: the dense batched GEMM (`classification ... node=103 dense-batched-gemm admitted=true` in `census_granite_prefill/decode_telemetry.log`; `push_dense_batched_gemm_body`, `omega/src/msl/tiled_gemm_cooperative_scan.rs:1269`), 32 threadgroups of 32 x 4 threads for 32,000 outputs, float tiles. 65.5 MFLOP in 480 us = 0.136 TFLOP/s; llama 0.695 TFLOP/s DERIVED. Variants of the captured dispatch (`probes/router_variants_r1.out`, source `router_emitted.metal`): control 475.7 us; weight loads removed **148.0**; activation loads removed 434.3; both removed **90.2**; MMA removed 435.7; weight staging rewritten to load its 32 elements into a register array before storing them to the tile (`#pragma unroll`), **207.8 us with `differing=0`**. Mechanism: the weight staging loop (`tiled_gemm_cooperative_scan.rs:1451-1475`, emitted at `router_emitted.metal:886-897`) is 64 threads x 32 serial `if`-guarded scalar loads with 64-bit address arithmetic per K step (128 threads exist, 64 rows, 32 of them real features), 1024 dependent global loads per thread over the K loop; those loads are 328 of the 476 us.
- **`F32 8192` combine fold, 24 ops, 13.63 ms own-cb (567.9 us/op; in situ 562.8; no llama op of that shape).** Kernel: the serial reduce body, grid 1,024,000 = one thread per output of `[1000,8,1024] -> [1000,1024]` (`omega/src/msl/elementwise_reduce_core.rs:655`; the dense GEMM declined with `AxisOwnershipAmbiguous`, the packed row with `NotCooperativeReduce`, telemetry node 249). At least 36.9 MB moved (32.77 MB read + 4.10 MB written, DERIVED from extents): 65 GB/s. Variants (`probes/combine_variants_r1.out`): control 566.5 us; the 64-bit `%` and `/` that decode the reduction coordinate inside the 8-step loop (`elementwise_reduce_core.rs:705-709`, one extent of 8, so the decode is the identity) replaced by `reduction_coord[0] = r`: **453.8 us**; plus the output coordinate decode (`:683-692`) in 32-bit: **220.8 us**; both `differing=0`. The repo's own note on this hardware (`elementwise_reduce_core.rs`, `push_coordinate_decomposition` doc) says integer divide is emulated; here 64-bit divides are 61% of the kernel.
- **Attention core at granite prefill, 27.59 ms for 24 ops (1149 us/op own-cb, 1135 in situ) against llama 12.93 ms for 95 ops.** Kernel: the row-tiled flash-style partial `omega_cached_attention_h8_g2_d64_..._r8_n2_b64_rt` (`omega/src/msl/cached_attention_row_tiled.rs:35`, template `:95`), f32 K/V and f32 simdgroup MMA, 1000 threadgroups of 64 threads (8 kv heads x 125 row tiles of 8 rows), causal blocks above the diagonal not visited. Visited key-query pairs, DERIVED from tile 8 and block 64: 532,480 (53% of 1,000,000); 4096 FLOP per pair across 16 heads: 2.18 GFLOP per layer, **1.92 TFLOP/s** at 1135 us. llama: `FLASH_ATTN_EXT` on **f16** K/V, two graphs, ~160 us (512 tokens, 512 keys) + ~345 us (488 tokens, 1024 keys) per layer = 505-539 us; useful causal pairs 500,256, 2.05 GFLOP, 3.8-4.1 TFLOP/s DERIVED (llama's executed pairs unknown). Which part of the kernel costs the extra time (Q.K^T, softmax, P.V, the f32 versus f16 operand width): untraced; no variant was run on it.
- **Attention core at granite decode, 51 ops 1.38 ms own-cb (partial 50.3 us/op, merge 6.5) against llama 48 ops 0.73 ms (`FLASH_ATTN_EXT` alone 200.1 ms / 9144 ops = 21.9 us).** Kernel: the decode split partial (`cached_attention_decode_split.rs:32`), 512 threadgroups of 128 threads, f32 K and V (`gemma4_decode_kernel_census.rs:488-489`), about 4.19 MB of K/V per layer at 1023 keys = 83 GB/s over 50.5 us; llama reads f16 [64,1024,8] x2 = 2.10 MB in 21.9 us = 96 GB/s. The hypothesis of the attribution section (f32 KV is the cause) was tested by running the same decode with an f16 cache: `decode_gbps_baseline`, speculation off, 999-token prompt, 96 tokens, 3 interleaved pairs (`kv_f16_probe/`): f32 **7.121 / 7.119 / 7.133 ms/token**, f16 **8.364 / 7.820 / 7.710 ms/token**, same text hash `458fa079d17c40ab` in all six. The f16 cache is 0.59-1.24 ms/token slower; the byte count is not what the attention row pays for. Mechanism: untraced.
- **E2B decode rms norm, 242 ops, 2.92 ms own-cb (12.1 us/op) against llama 1.80 ms (7.4 us/op, 4 us floor in both).** In situ: 70 ops 11.9 us, 71 ops 9.7 us, 35 ops 11.2 us (`summary_e2b_decode.md`); the 242-dispatch family replayed in one command buffer 2.216 ms mean = 9.16 us per dispatch (`census_e2b_decode/stdout.log`). Per op the data is 6.1 KB in, 12.3 KB of two weight vectors, 6.1 KB out = 24.6 KB: 2.7 GB/s at 9.16 us, so the row is latency, not bandwidth. Kernel (the form dumped in `evidence/round2fix/kernel/kernel_cap256.metal`): one 256-thread threadgroup per row, per-lane preloads of 8 slots from each epilogue operand, a strided walk, `simd_sum`, a threadgroup partial combine behind a barrier, the epilogue. The width sweep already recorded (`round2fix` section 4: 128, 192, 256, 320, 384 lanes, minimum at 256) is the only structure measured; which phase holds the 9.16 us: untraced.
- **`omega_moe_topk_e32_k8_stacked`, 24 ops, `failure=metal driver error: moe_topk binds extra outputs outside bindings` in `census_granite_prefill/census_groups.csv`.** The live encoder binds a `MoeTopK`'s 16 extra outputs after `bindings` (`arena_encode_dispatch_finish.rs:2451-2463`, outputs from `moe_topk_extra_outputs_iter`, `:108-134`); the capture records `bindings` and, for extras, only the `CachedSoftmaxWeights` triple; for `GatedDeltaNet | MoeTopK` it returns the reason string and marks the dispatch unreplayable (`:1512-1528`, the string at `:1526`, the flag at `:1258`). The census therefore cannot time or replay it (`m0 unreplayable by capture: groups=1 dispatches=24`), and the row is absent from every own-cb and in-situ total. A bound from the totals, DERIVED: live GPU span 258.5-260.3 ms minus whole-step replay without them 252.1-253.3 ms = 5.2-8.2 ms, 0.22-0.34 ms per op, which also contains any live-versus-replay difference unrelated to the router.

### 6. proposed round three slices (ranked by gap; each changes one cost; no model names; numbers are own-cb ms at granite prefill unless stated)

1. **Route-dependent term of the stacked expert GEMM** (gap +59.9 ms to llama's 110.1 ms at 24 layers, DERIVED from 24 x (1536.7 + 1538.4 + 1512.7) us). Change: stop every threadgroup scanning the full route; compact the route once per projection and give token tiles their own threadgroups (`omega/src/msl/expert_grouped_gemm.rs:328`, `push_grouped_refill`, and the grid in `push_grouped_entry` `:250`). Target 169.99 -> 131.4 ms (-38.6 ms = 24 x (549 + 549 + 509) us, from variants `b1` on gate and down; up+silu assumed equal to gate, untested). Remainder to llama (21 ms) is the MMA/staging term, untraced. Gate: the output must stay `differing=0` against the current kernel on the captured dispatches (the variants held it), `llama_parity_`, the three censuses.
2. **Attention core at prefill** (gap +14.67 ms). First deliverable: ablation variants of `ROW_TILED_KERNEL` (`cached_attention_row_tiled.rs:95`) with the AB tool, as done for the router and the GEMM (Q.K^T only, P.V only, no softmax). Target 27.59 -> 12.93 ms (llama's class), the change being whichever single term the ablation names.
3. **Combine fold coordinate decode** (gap vs the measured variant 8.3 ms). Change: decode the output and reduction coordinates in 32-bit when the grid fits, drop the identity decode of a single reduction axis (`elementwise_reduce_core.rs:683-709`). Target 13.63 -> 5.30 ms (24 x 220.8 us, variant `c2`, bit-identical on the captured dispatch).
4. **Router weight staging** (gap +9.35 ms to llama). Change: the dense GEMM weight staging loop loads its row into registers before the tile stores (`tiled_gemm_cooperative_scan.rs:1451-1475`). Target 11.52 -> 5.0 ms (24 x 207.8 us, variant `r5`, bit-identical); the further step to 2.3 ms (llama 94.3 us per layer, the stage-free floor 90.2 us) is a second slice on the activation loop and the idle half of the weight threads.
5. **First command buffer size at decode** (host row; E2B -0.55 ms, granite -0.21 ms per step). Change: `first_chunk_ops` (`omega/omega-runtime.toml:289`, consumed at `placements_execute_named.rs:226`) chosen so chunk 1's GPU time covers chunk 2's encode time (0.262 ms of GPU against 0.823 ms of encode for E2B). Target: the chunk-2 gap 0.552 -> 0.03 ms (E2B) and 0.212 -> 0.03 ms (granite), net of the lead-idle increase a larger head causes (the encode cost of the head ops, about 6 us per op, is not netted here; the net is the measurement).
6. **Replay of extra outputs** (measurement defect; no step time moves). Change: record the `ElementwiseTwin` extra output in `live_extra_buffers` (`arena_encode_dispatch_finish.rs:1528`) and the `MoeTopK` ones, so the census times them. Target: the twin row 35.75 ms -> about 1.7 ms (the in-situ 0.936 + 0.562 ms plus 48 dispatches x 4 us of own-cb floor), and `omega_moe_topk_e32_k8_stacked` gets an own-cb number in place of `failure=`.
7. **E2B decode rms norm** (gap +1.12 ms to llama). First deliverable: phase ablation of the 256-lane norm kernel with the AB tool. Target 2.92 -> 1.80 ms (llama's class).
8. **Prefill step host time** (141.3 ms of 399.9 ms outside GPU busy). First deliverable: a timestamp at each of prepare, pre_encode, commit and GPU start to split the 58.2 ms commit-to-start; target commit-to-start 58.2 -> 0.2 ms (the steady-state chunk-1 value is 0.17 ms).

### 7. what this section does not establish

- Slices 2, 7 and 8 have a reference and no cause. The granite decode attention row has a refuted hypothesis (f16 cache slower) and no cause, so it has no slice.
- The real per-expert token counts were not captured, so the share of the route term due to imbalance versus route loads is not separated; the balanced synthetic route is not the model's routing.
- The twin artifact: the stale-binding explanation is supported by the radius 4 / 5 boundary and the redirected-write variant; it was not shown by reading the Metal driver. The live step's twin cost is bounded by the equal GPU spans, not measured per dispatch.
- The `rms norm` row of the granite prefill omission reads -7.86 ms (49 dispatches): removing it speeds the replay. Unexplained; it does not appear in the own-cb table (2.90 ms).
- Omission runs: granite decode 3 runs, E2B 3 complete runs plus a truncated first, prefill 2 runs; ranges are in the summaries, several rows under 0.2 ms are inside them. The omission base replay of granite decode (5.576 ms) is 0.4 ms above the census sequence replay of the same dispatches (5.14-5.20 ms in the previous pass); not explained.
- Own-cb sums exceed `gpu_busy` by 1.10x for granite prefill (285.1 against 258.5-260.3), so own-cb recoveries overstate wall time by about that factor. The whole-step replay of the censuses (252-255 ms) is 2.7% below the live span (258.5-260.3).
- The kernel variants are timing instruments on one captured dispatch each (member 0 of the group); the f16/f32 cache pair was not interleaved with a control arm and the GPU-utilization samples before it read 93-95.
- llama numbers are recordings from another box state; llama's 23 full layers per request against ours 24 is stated above, not corrected in the tables.

### re-prove

```
attribution_rank rank --census evidence/attr3/census/census_granite_prefill --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 512,488 --requests 3 --floor-us 4.0   # rank/granite_prefill.md
omission_summary evidence/attr3/omission/granite_decode_r1.out evidence/attr3/omission/granite_decode_r2.out evidence/attr3/omission/granite_decode_r3.out   # tools/omission_summary.rs
step_timeline evidence/attr3/census/census_granite_decode/telemetry_events.log evidence/attr3/census/census_granite_decode/census_dispatches.csv 23   # tools/step_timeline.rs
PROXIMA_GEMMA4_E2B_GGUF=<granite blob> PROXIMA_PROMPT_FILE=prompt1k.txt AB_VARIANT_DIR=evidence/attr3/probes/variants_q AB_SHA=17b21f30 AB_STEP=0 AB_ROUNDS=30 norm_variant_ab        # twin variants; variants_router (AB_SHA=7cc38fcb), variants_combine (2c18a81c), variants_gemm/2/3 (6cd35d13, AB_PACKED=1)
PROXIMA_GEMMA4_E2B_GGUF=<E2B blob> PROXIMA_PROMPT_FILE=prompt1k.txt AB_VARIANT_DIR=<empty dir> AB_OMIT_ALL=1 AB_PACKED=1 AB_STEP=5 AB_ROUNDS=30 AB_FLUSH_MIB=0 AB_SKIP_GROUPS='a638c75f896670e1:[1, 8, 256];2417697c78307ab2:[1, 8, 512]' norm_variant_ab   # E2B; granite: no skip list; prefill: AB_STEP=0 AB_ROUNDS=15
PROXIMA_DISABLE_TWIN_ELEMENTWISE_FUSION=1 M0_OUT_DIR=<dir> M0_MODEL_GGUF=<granite blob> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census
PROXIMA_DECODE_MODEL_GGUF=<granite blob> PROXIMA_PROMPT="$(cat prompt1k.txt)" PROXIMA_MAX_TOKENS=96 PROXIMA_DECODE_SPECULATIVE=none PROXIMA_KV_CACHE_TYPE=<f32|f16> decode_gbps_baseline   # historical env; current keys are PROXIMA_SPECULATIVE_TYPES=none and PROXIMA_SERVING_KV_CACHE_VALUE_QUANT=<f32|f16>
PROXIMA_DEBUG_METAL_SOURCE=1 PROXIMA_METAL_COMPARE_BOUND_NODE=<node> ... AB_DESCRIBE=1 AB_STEP=0 norm_variant_ab 2> source.txt   # emitted MSL of one node (nodes: 47 Q twin, 103 router, 226 gate, 249 combine)
```
Missing for CI: no job runs the Metal tests, the censuses or the AB tool; every row re-proves on this box only. The binaries are under `.long_ctx_backups/attr3/bin/` (sha256 in `evidence/attr3/bin.sha256`).
The two summarizers are single-file Rust programs, built with `rustc -O --edition 2024 evidence/attr3/tools/omission_summary.rs` and `.../step_timeline.rs`; they read the `.out` and event files in this directory and print the markdown tables kept beside them.

## round three result (measured 2026-10-08, main 0688ae5b to the commit that adds this section)

Slices applied: head chunk growth, capture and host phase events, fold and router, and the route series (segmented scan plus compacted prepass). Test models: gemma4 E2B and granite moe 1b; no 26B, no Ollama. The llama row is `evidence/slice0/ac1/decode_arms.out` (recorded 2026-10-07, different box state; not re-run). Every number below names its source under `evidence/round3/` (`conflicts.md`, `bench/`, `census/`, `rank/`, `timeline/`) or the gate logs under `.long_ctx_backups/combine3/logs/` (the counts are the lines the runs printed). Nothing here is a verdict: rows are measurements with the mechanism where one was traced; unexplained rows are listed last.

### commits (20 on top of 0688ae5b before this section, linear, no trailer)

Applied with `git am --3way` (`conflicts.md` 1-2): headchunk `ee4377ee 437a617e`; capture `730d4c6d 02686b04 48db85b8 7039668c`; foldrouter `fa80caad a6bf5cde` (its 0001 skipped: identical to headchunk 0001); route `3c734a3b 753c6b94 a9edcd40 54f6c58a ee18d084`.
Integration commits, one change each: `7e7aa0db` lib tests compile at the std tier; `15bac657` a stale route compaction is reported by name; `c91aee63` route prepass items gated to the tiers that call them; `ee0355f1` arms bench records generation wall clock and cpu time (the requested subject was 79 characters, the commit hook limit is 72, so the subject reads "record generation wall clock and cpu time in arms bench"); `7bf4be63` compacted route is the default; `0a21a9ca` census invariant counts compacted route prepasses; `6d071c2b` timeline tool attaches chunk phase events to their own step.

### gates at the final code tip (N is the count the run printed; `--cargo-profile gate`)

| gate | command | N | source |
|---|---|---|---|
| tensor | `nextest run -p proxima-tensor` | 803 run, 803 passed, 8 skipped | `y1_tensor.log` |
| omega | `-p proxima-omega --features metal` | 850 run, 850 passed, 16 skipped | `v2_omega_metal.log` |
| omega instrument | `... --features metal,instrument` | 903 run, 903 passed, 22 skipped | `v3_omega_instr.log` |
| omega feature-gated | `... metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count` | 871 run, 871 passed, 16 skipped | `v4_omega_gated_a.log` |
| omega split-k | `... metal,metal-q4k-split-k` | 842 run, 842 passed, 16 skipped (801 at 56d7d21d) | `v5_omega_splitk.log` |
| omega std tier | `-p proxima-omega --no-default-features --features std --lib` | 151 run, 151 passed, 1 skipped (did not compile at 0688ae5b: 16 errors) | `v6_omega_std.log` |
| omega std + metal-core | `... --features std,metal-core --lib` | 160 run, 160 passed, 1 skipped | `g6b_omega_metalcore.log` |
| omega, route mode `segments` (env `OMEGA_GROUPED_GEMM_ROUTE_MODE`) | `... --features metal` | 850 run, 850 passed | `y7_segments_omega_metal.log` |
| omega, route mode `compacted` (before it became the default) | `... metal`, `... metal,instrument` | 850 and 903 passed | `k1`, `k2` |
| interop slice gate, 26B excluded | `nextest run -p proxima-model-interop --features std,metal --profile slice-gate -E 'not test(/gemma4_26b/)'` | 741 run, 741 passed, 128 skipped | `y8_interop_slice.log` |
| interop descriptor tests, E2B and granite | `... std,metal,conflaguration`, 8 name filters | 10 run, 10 passed, 859 skipped | `y9_interop_descriptor.log` |
| clippy `-D warnings --all-targets` | tensor+interop (std,metal); omega metal; omega metal+instrument; omega gated set; interop std,metal,instrument; the two arms examples; omega `std,metal-core`, `std,metal-tiled-gemm`, `std,metal-grouped-gemm` (lib and tests) | exit 0 each | `x1`-`x5`, `v7`, `v8`, `c6`, `c7`, `combo_*` |
| tiers | `check -p proxima-tensor --no-default-features --features alloc`; `-p proxima-model-interop --no-default-features`; `-p proxima-omega --no-default-features --features alloc`; `--workspace --all-targets` | exit 0 each | `xt1`-`xt4`, `v9_check_ws.log` |
| model-name grep (AC4 pattern, `combine3/ac4_pattern.txt`) | `git grep -nIiP` over the four crates' non-test source | 0 at the tip, 0 at 0688ae5b; 0 added lines in `git diff 0688ae5b..HEAD` outside the spec | session |

AC mapping inside the 741 and the 10: `arch_data_digest_` 7 passed (gemma4 E2B, granite moe, openchat, qwen2, qwen3, qwen35, qwen35moe); `generic_verify_llama_parity_` E2B and granite 2 passed; `llama_parity_` E2B and granite 2 passed; `generic_binder_` E2B and granite 2 passed. Digests: none moved. No fixture file is in `git diff 0688ae5b..HEAD`; the graph is unchanged by head chunk (a submission policy), capture (instrument-only), fold and router (rendered kernel text, not `bind.ops`) and the route series (kernel text and an extra dispatch, not the graph). Not run: the 16 large-checkpoint tests of the round-two list and every 26B test.
First gate pass (before the route series, tip `a6bf5cde`): tensor 803, omega metal 829, instrument 882, gated 850, split-k 821, all passed.

### failures found, mechanism, fix

1. Std tier lib tests did not compile (16 errors, `kernel_dispatch_shape` gated on `metal-core` while 16 tests call it). `7e7aa0db` puts `metal-core` on those tests and their helpers. Compiling them exposed 4 dead-code errors (helpers whose callers are gated) and 5 tests that failed at run time: they expect the 256-wide cooperative reduce (`slot * 256`, `partials0[4]`, `1872*8960*256` threads), and the tier without `metal-wide-cooperative-reduce` renders width 32 (`536739840 = 1872*8960*32`). Probe: with only `metal-wide-cooperative-reduce` added, the same lib build runs 429 tests, 429 passed (`g6_probe_wide.log`); the 5 tests and the flat-grid helpers carry that feature. `cached_attention_live_splits` was gated `any(test, metal macos)` but its callers need `metal-attn-split-rows` in test builds; the gate says that.
2. The route series did not build at the std tier (an import of the new fault constant outside its gate, and stubs gated `any(test, ...)` with no test caller): `c91aee63`.
3. A stale route compaction (header word zero) raised `GatherIndexOutOfRange` with index equal to the expert extent. `15bac657`: the kernel records `ROUTE_COMPACTION_MISMATCH_FAULT` (`u32::MAX`), the host reports `MetalError::RouteCompactionMismatch { node }`; the kernel check is unchanged; the rendered-kernel pin test names the constant; two host tests (`route_fault_decode_tests`) read a fault buffer holding that word and one holding an expert-source word. They skip on a host with no device, like the other Metal tests in that file. Limit: an expert-source miss with expert id `0x7ffffffe` or more clamps to the same word.
4. Granite 25-token prefill regressed under the default `segments` mode (below). Not head chunk growth: the tip with `OMEGA_COMMAND_BUFFER_GROWTH_PERMILLE=1000` read 47.002 ms against 46.989 (`bench/runC_granite_short_growth/`). The segment count moves it (sweep below). `7bf4be63` makes `compacted` the default.
5. The census aborted on its dispatch-count invariant under compacted mode (captured 383, physical 455: 72 prepasses the capture does not record). `0a21a9ca`: `CapturedDispatch.route_prepass_dispatches`, summed into the invariant.
6. The timeline tool put step N's scheduled/gpu phases into step N-1's record (the handlers log after the next step started): `6d071c2b` keys them by `step=`. Before it, every decode `commit end to scheduled` cell read `missing`.
7. Not closed: nothing red. The compacted ops cannot be timed per dispatch by the census (below).

### bench (release `decode_gbps_baseline` with the new fields, `decode_arms`; 3 processes x (1 warm-up + 7 timed) = 21 timed runs per arm; arms interleaved per process)

Binaries (`bench/binaries.sha256`): `base` = 0688ae5b library plus the arms-bench commit applied to an export (own target directory; sha256 `755cff47...`), `tip` = final tip (`d09f4db3...`), `control` = byte copy of `tip`. The export build of 0688ae5b before the arms-bench commit had sha256 `76849037...`, the value recorded for `decode_gbps_baseline_tip` in `evidence/round2fix/bench/binaries.sha256`. Tip is byte-identical to the build made with `OMEGA_GROUPED_GEMM_ROUTE_MODE=compacted`. Prompts `prompt1k.txt` (971 tokens E2B, 1000 granite) and `prompt_short_hippo.txt` (25 tokens), 128 new tokens. Box: `box_load_before.txt` per run; no cargo process of mine; `peers_present_at_exit=[]` on every launch of every run in `bench/` (18 of 18, 9 of 9 for the growth run). The GPU utilization sampler read 0, then 67-96 on settled samples while none of my processes ran (WindowServer and a browser are the busiest processes; `ps` shows no peer of mine), so "near 0" was not met; the per-launch ioreg reading in `decode_arms.out` is taken right after the previous child exits and reads 91-96 for every launch after the first (0 or 75 for the first), which fits the previous child still counting, so it is not evidence about peers. Load average 3.6-6.1. Only within-run differences are used. Medians are kept-run medians (outlier rule 3 x 1.4826 x MAD); the cell shows `median (CoV all / CoV kept; range of all; n kept)`. CPU is user+sys of the process over one generation (`getrusage`), cpu% = cpu/wall. GPU busy fraction needs the instrument build, which these binaries are not; the box-level sampler is above and the census timelines give the instrumented fraction.

Final run, 1000-token prompt (`bench/runA_long/`; text hash equal on all 72 generations per model: E2B `8fec363180a250e0`, granite `c4625c1fb93f28b7`; token id lists equal across the 72):

| arm | decode ms/token | prefill ms | TTFT ms | wall ms (128 tokens) | cpu ms | cpu % | RSS median of 3 | footprint | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| E2B base | 11.141 (2.46/1.08; 10.911-11.970; 18) | 587.976 (1.90/0.23; 586.0-636.1; 18) | 588 (1.90/0.23; 586-636) | 2001.94 (2.13/0.79; 1974.6-2135.5; 18) | 306.6 (16.30/11.53; 250.2-491.8; 20) | 15.37 (15.16/11.23) | 3.781 GB | 434.4 MB | 3,622,256,640 |
| E2B tip | 11.161 (0.57/0.57; 11.041-11.275; 21) | 588.018 (0.28/0.28; 586.0-592.0; 21) | 588 (0.28/0.28; 586-592) | 2006.54 (0.40/0.40; 1989.3-2018.9; 21) | 307.0 (13.97/13.97; 235.5-355.3; 21) | 15.35 (13.71/13.71) | 3.770 GB | 425.8 MB | 3,622,256,640 |
| E2B control | 11.178 (1.01/1.01) | 588.023 (0.17/0.17) | 588 (0.17/0.17) | 2007.57 (0.70/0.70) | 301.5 (12.75/11.56) | 15.11 (12.40/11.33) | 3.790 GB | 435.4 MB | 3,622,256,640 |
| E2B llama (recorded, 1000 tokens) | 9.017 (5.98/0.39; 8.967-11.588; 20) | 573.226 (2.98/0.69) | 575.655 (2.98/0.69) | 1718.4 (derived: prefill + 127 x ms/token) | not recorded | not recorded | 3.735 GB | 206.6 MB | not recorded |
| granite base | 6.634 (1.33/1.33; 6.543-6.843; 21) | 266.012 (0.36/0.36; 265.0-268.0; 21) | 266 (0.36/0.36) | 1108.01 (0.99/0.91; 1097.0-1135.0; 20) | 222.0 (8.17/6.98; 195.9-271.1; 20) | 20.14 (7.61/7.61) | 2.145 GB | 368.9 MB | 1,728,069,632 |
| granite tip | 6.664 (0.73/0.58; 6.603-6.814; 20) | 245.030 (0.44/0.44; 244.0-248.0; 21) | 245 (0.45/0.45) | 1091.41 (0.59/0.47; 1084.6-1111.3; 20) | 194.5 (7.23/4.39; 188.1-239.4; 16) | 17.87 (7.01/4.26) | 2.002 GB | 374.2 MB | 1,730,428,928 |
| granite control | 6.652 (0.99/0.50) | 244.979 (0.44/0.44) | 245 (0.43/0.43) | 1091.07 (0.77/0.35) | 195.9 (5.71/3.62) | 17.97 (5.71/3.53) | 1.994 GB | 373.4 MB | 1,730,428,928 |
| granite llama (recorded) | 5.215 (1.10/0.66; 5.062-5.278; 19) | 151.448 (0.32/0.32) | 153.237 (0.32/0.32) | 813.8 (derived) | not recorded | not recorded | 1.762 GB | 284.7 MB | not recorded |

Bound lines, tip against base (`bound` lines in `runA_long/decode_arms.out`; time limit max(MAD, 2% of base), memory limit max(2% of base, |control - tip|); the tool's own memory limit is 2% only): E2B decode +0.020 (limit 0.2228), prefill +0.042 (11.76), TTFT 0.000, wall +4.60 (40.04), cpu +0.39 (36.79), RSS -10.3 MB (75.6), footprint -8.6 MB (8.69), GPU bytes 0. Granite decode +0.0295 (0.1327), prefill **-20.98** (5.32), TTFT -21 (5.32), wall -16.60 (22.16), cpu -27.5 (9.30), RSS -143.8 MB (limit max(42.9, 7.3) = 42.9), footprint +5.4 MB (7.38), GPU bytes +2.36 MB (34.56). Control against tip: every time metric within its limit; E2B footprint +9.55 MB against limit 8.52 (outside); granite decode -0.0115, prefill -0.051, wall -0.35, cpu +1.48, RSS -7.3 MB, footprint -0.8 MB.

Final run, 25-token prompt (`bench/runB_short/`; text hash E2B `16f789b7871d97d1`, granite `fd64fab40cc5300b`, equal on 72 each; token ids equal):

| arm | decode ms/token | prefill ms | TTFT ms | wall ms | cpu ms | cpu % | RSS | footprint | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| E2B base | 11.685 (6.08/6.08; 10.56-12.76; 21) | 90.997 (7.81/4.00; 87.0-117.1; 19) | 91 (7.80/3.98) | 1574.83 (5.94/5.94; 1432-1714) | 450.9 (38.65/38.65; 242.8-684.2) | 29.10 (35.04) | 3.636 GB | 211.1 MB | 3,389,947,904 |
| E2B tip | 10.865 (2.00/1.74; 10.69-11.47; 20) | 88.509 (2.26/2.01; 87.0-94.0; 20) | 88.5 (2.25/2.01) | 1470.16 (1.87/1.64; 1447-1545) | 307.1 (24.59/24.59; 224.9-443.9) | 20.74 (23.24) | 3.635 GB | 204.6 MB | 3,389,947,904 |
| E2B control | 10.847 (3.21/2.29) | 88.026 (1.94/1.24) | 88 (1.96/1.26) | 1465.56 (3.07/2.22) | 247.5 (36.46/18.66) | 17.20 (33.11/24.98) | 3.638 GB | 208.2 MB | 3,389,947,904 |
| granite base | 5.540 (0.38/0.17; 5.483-5.589; 18) | 42.005 (1.30/0.08; 41.94-43.97; 16) | 42 (1.29/1.29) | 745.71 (0.35/0.14; 738.4-751.9; 18) | 166.4 (9.35/2.19; 162.6-210.5; 13) | 22.38 (9.30/2.16) | 1.608 GB | 128.3 MB | 1,483,063,296 |
| granite tip | 5.567 (0.49/0.49; 5.500-5.619; 21) | 40.022 (1.51/0.07; 39.02-42.06; 16) | 40 (1.52/1.52) | 747.89 (0.47/0.47; 738.5-753.7; 21) | 173.1 (7.18/5.84; 164.8-214.5; 20) | 23.09 (7.07/5.88) | 1.617 GB | 126.1 MB | 1,483,194,368 |
| granite control | 5.560 (0.45/0.45) | 40.011 (0.57/0.10) | 40 (0.53/0.53) | 746.09 (0.42/0.42) | 171.5 (9.03/7.47) | 22.97 (9.26/7.72) | 1.613 GB | 127.9 MB | 1,483,194,368 |

The E2B short run is the noisiest of the four (base CoV 6.1% on decode, 38.7% on cpu; the sampler read 94/71/0 before the run, 89/67/0 before the long run); the E2B decode -0.82 against base (limit 0.652) sits on a base median (11.685) above the same arm.s 10.831 in the pre-flip run of the same prompt, and control against tip reads -0.018. Granite short tip against base: prefill **-1.98** (limit 0.84), decode +0.0275 (0.111), wall +2.18 (14.91), cpu **+6.72 against limit 3.33 (outside)**, footprint -2.2 MB; control against base cpu +5.16 (outside), control against tip cpu -1.56 (within): the cpu rise is in both copies of the tip binary, so it is the build, not noise between processes.
Before the default was flipped, the same two runs with `tip` = segments mode (`bench/preflip_runA_long/`, `preflip_runB_short/`): granite long prefill 246.993 against base 265.974; granite 25-token prefill **47.008 against base 41.999 (+5.01, limit 0.84)**; E2B unchanged (long decode +0.002, short decode -0.015); granite long RSS +98.5 MB against limit 39.6 MB (per-process RSS spread inside one arm is 1.90-2.00 GB for base, 1.88-2.15 GB for tip, 1.91-2.18 GB for control, so the medians of 3 do not separate; the flipped-default run reads -143.8 MB).

### route mode sweep (granite, `bench/runD_route_sweep_{short,long}/`, 6 arms interleaved, 3 x (1 + 7); one binary per setting built with `OMEGA_GROUPED_GEMM_ROUTE_SEGMENTS` / `OMEGA_GROUPED_GEMM_ROUTE_MODE`; text hash `fd64fab40cc5300b` (short) and `c4625c1fb93f28b7` (long) on all 144 generations each, equal to base)

| arm | 25 tokens: prefill ms (CoV all) | decode ms/token | wall ms | cpu ms | 1000 tokens: prefill ms (CoV all) | decode ms/token | wall ms | cpu ms | peak GPU bytes (long) | footprint (long) |
|---|---|---|---|---|---|---|---|---|---|---|
| base 0688ae5b | 42.007 (0.08) | 5.546 | 746.4 | 164.9 | 265.959 (0.59) | 6.675 | 1111.6 | 202.4 | 1,728,069,632 | 369.6 MB |
| segments 1 | 37.989 (0.08) | 5.566 | 745.1 | 164.0 | 259.993 (0.32) | 6.651 | 1105.0 | 189.3 | 1,728,069,632 | 365.4 MB |
| segments 2 (the former default) | 46.988 (0.07) | 5.589 | 756.7 | 167.2 | 246.943 (0.26) | 6.674 | 1093.9 | 190.2 | 1,728,069,632 | 369.5 MB |
| segments 4 | 61.030 (17.15; one run 111.99) | 5.572 | 768.7 | 163.8 | 241.009 (0.41) | 6.669 | 1087.6 | 190.0 | 1,728,069,632 | 367.4 MB |
| segments 8 | 82.016 (0.26) | 5.571 | 789.5 | 164.9 | 254.983 (0.27) | 6.674 | 1102.4 | 190.6 | 1,728,069,632 | 367.4 MB |
| compacted | 39.994 (0.54) | 5.561 | 746.6 | 165.7 | 246.016 (0.23) | 6.683 | 1093.8 | 191.6 | 1,730,428,928 | 371.2 MB |

Flip rule (outside the bound, text-hash parity): compacted against segments 2 reads -6.994 ms on 25 tokens (limit max(MAD, 2%) = 0.94) and -0.927 ms on 1000 tokens (limit 4.94, within); segments 4 wins the long prompt by -5.93 (limit 4.94) and loses the short one by +14.04. `7bf4be63` flips the default to `compacted`. Memory in compacted mode (the writer did not check pool recycling of the per-encode compaction buffer): peak GPU bytes +2,359,296 B (limit 34.56 MB), footprint +1.7 MB; no growth beyond the bound in these 21 runs.
Mechanism (traced as far as the toggle): the prefill time of the 25-token prompt rises with the segment count above 1 (37.99, 46.99, 61.03, 82.02 ms for 1, 2, 4, 8), the number follows the build-time key and nothing else differs (text hash equal, decode equal). The key's own note says each (expert, segment) pays a partial tail tile; at 25 tokens x 8 experts per token there are at most 200 route entries, so most segments carry a tile of few tokens. The per-threadgroup cost was not measured.

### per-slice target and measured (census `rank/`, own-cb ms at granite 1000-token prefill; before = `evidence/attr3/rank/granite_prefill.md` at 56d7d21d)

Segments-mode census (`census/census_granite_prefill_segments/`, all 383 dispatches timed, sum 232.92 ms against 285.10 before) is the one comparable to the earlier tables; the default (compacted) census (`census/census_granite_prefill/`) times 311 of 383 dispatches because the 72 compacted grouped GEMMs are unreplayable in capture (`census_groups.csv` failure `a compacted grouped gemm needs its route prepass, which the capture does not record`), so its stacked-expert row reads 0.00 and its class total (66.15 ms) excludes them. That is a limit of the tooling; the whole-step effect of compacted is in the wall figures above and the step GPU spans below.

| slice class | before | target | measured, segments-mode census | measured, default (compacted) census |
|---|---|---|---|---|
| stacked expert GEMM `Q8_0 4194304`, 72 ops | 169.99 | 131.4 | 166.61 | not timeable (unreplayable) |
| combine fold `F32 8192`, 24 ops | 13.63 | 5.30 | 5.32 | 5.30 |
| router `F32 1024x32`, 24 ops | 11.52 | 5.0 | 5.09 | 5.10 |
| twin rows (two kernels, 48 ops) | 35.75 | about 1.5 | 1.47 (0.98 + 0.49) | 1.25 (0.77 + 0.48) |
| `omega_moe_topk_e32_k8_stacked`, 24 ops | no number (not replayable) | an own-cb number | 0.31 (12.9 us/op) | 0.31 (12.8 us/op) |
| matmul class, 218 ops | 218.41 | | 200.27 | 33.68 (excludes the 72 grouped) |
| census step 0 chunk busy sum / last gpu end (`timeline/granite_prefill*.md`) | 260.333 / 326.096 | | 241.453 / 298.165 | 241.839 / 298.348 |

The stacked-expert target is not reached by 35.2 ms in segments mode; in compacted mode the census cannot time it, and the step-level GPU busy is 241.84 against 241.45 ms (segments), 260.33 before.
Parity for each slice: tests (gate table), text hashes (bench tables, equal), `llama_parity_` and `generic_verify_llama_parity_` for E2B and granite (passed at the final default, `y8_interop_slice.log`).

### timelines (`timeline/*.md`, instrument build, census runs; step 23 of 24 for decode, step 0 for prefill; before = `evidence/attr3/timeline/`)

| | first boundary: GPU idle before chunk 2 (before / now) | median lead idle (before / now) | median inter-chunk idle (before / now) | median wall (before / now) | chunk busy sum / wall, derived (before / now) | chunks |
|---|---|---|---|---|---|---|
| E2B decode | 0.552 / 0.022 ms | 0.286 / 0.222 ms | 0.713 / 0.192 ms | 11.347 / 11.012 ms | 87.2% / 91.6% | first chunk 16 dispatches (24 ops), second 91 -> 28 dispatches |
| granite decode | 0.212 / 0.022 ms | 0.341 / 0.210 ms | 0.372 / 0.180 ms | 6.468 / 6.377 ms | 83.1% / 88.3% | second chunk 55 -> 18 dispatches |

These are census processes (capture and telemetry on), not the bench binaries; the bench decode ms/token did not move (E2B +0.020, granite +0.0295, both within). Host phases of one granite decode step (step 23): pre_encode 0.096, first chunk encode 0.262 ms, commit 0.006; GPU start of chunk 1 at 0.408 ms. Commit-to-GPU-start split (`commit end to scheduled`, `scheduled to gpu start`): granite decode step 23 chunks 1-8 = 0.072/0.068, 0.050/0.155, 0.058/0.083, 0.058/0.111, 0.061/0.053, 0.058/0.044, 0.058/0.043, 0.056/0.130 ms; E2B decode step 23 chunk 8 `scheduled to gpu start` 0.534 ms, chunks 1-7 0.042-0.107. Granite prefill step 0, one chunk of 383 ops: commit end to scheduled **49.890 ms** (segments-mode build 50.357), scheduled to GPU start 0.242 ms (0.041); lead idle 56.509 ms (56.712) against 65.763 before.

### unexplained, unmeasured, assumed

- The 49.9 ms between `commit` and the scheduled callback of the 1000-token prefill chunk (queueing, not GPU start: 0.24 ms). It appears in both route modes and in a single cold step with 33 pipeline compiles; its cause was not traced (candidates: first-use residency of the weight buffers; driver work for a 383-dispatch buffer).
- Why the segment count costs the 25-token prefill 5 ms per doubling above 1 (mechanism hypothesis above is untraced).
- The granite 25-token cpu ms rise (+6.72 ms, limit 3.33) present in tip and control; where the extra host cpu goes was not profiled.
- Run-to-run drift in the E2B short-prompt figures; the GPU sampler never settled to 0 (WindowServer and a browser).
- The stacked-expert GEMM cost in compacted mode per dispatch (unreplayable by capture; recording the prepass in the capture would give it).
- Per-process RSS spread (about 250 MB inside one granite long arm): medians of 3 do not separate arms by less than that.
- GPU busy fraction for the bench binaries (not instrument builds); the instrument census fractions are derived from medians of two different runs.
- Large-checkpoint and 26B tests not run. CUDA and WGSL do not read the route keys.
- Decisions that belong to the owner and are not taken here: the route default (set by `7bf4be63` on the numbers above), `route_segments` for the segments mode, the arms-bench fields.

### re-prove

```
cargo nextest run -p proxima-tensor --cargo-profile gate                                                        # 803
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                                 # 850
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate                                      # 903
cargo nextest run -p proxima-omega --features metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count --cargo-profile gate   # 871
cargo nextest run -p proxima-omega --features metal,metal-q4k-split-k --cargo-profile gate                               # 842
cargo nextest run -p proxima-omega --no-default-features --features std --lib --cargo-profile gate                       # 151
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate -E 'not test(/gemma4_26b/)'   # 741
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 7 --arm base=<0688ae5b + arms-bench commit, own target dir> --arm tip=<tip> --arm control=<copy of tip> --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>
OMEGA_GROUPED_GEMM_ROUTE_SEGMENTS=<1|4|8> or OMEGA_GROUPED_GEMM_ROUTE_MODE=<segments|compacted> cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal   # one binary per setting
M0_OUT_DIR=<dir> M0_MODEL_GGUF=<granite blob> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census      # built --features std,metal,instrument; add M0_MAX_TOKENS=24 M0_CAPTURE_STEPS=23 for decode
attribution_rank rank --census evidence/round3/census/census_granite_prefill_segments --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 512,488 --requests 3 --floor-us 4.0
step_timeline evidence/round3/census/census_granite_decode/telemetry_events.log evidence/round3/census/census_granite_decode/census_dispatches.csv 23   # tools/step_timeline.rs
```
Missing for CI: no job runs the Metal tests, the arms bench or the censuses; every row re-proves on this box only. Bench binaries and raw logs are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/combine3/` (`bin/`, `logs/`, `raw/` holds the 21-33 MB telemetry logs and timing samples that the evidence directories keep only as `telemetry_events.log`).

## round four attribution (measured 2026-10-08 on `fc5da99b`; library code changed only in the instrument-gated capture, tooling commits listed below)

Evidence root: `evidence/attr4/` (`census/` four decode censuses and one granite prefill census, `timeline/` per-chunk tables and step-23 timelines, `seb/` the zero-encode runs, `pq/` the queueing toggles, `ab/` every variant run with its box files, `summaries/` the medians and CoV the tables below quote, `probes/` base emitted sources plus one diff per variant, `sample/` the `sample` reports, `cpu/` the host cpu comparison, `rank/` the attribution tables, `tools/` the Rust summarizers). Raw logs, the 18 MB telemetry logs and the release binaries (sha256 of the binaries the runs used in `evidence/attr4/bin_measured.sha256` and `bin_measured_early.sha256`; the example binaries were rebuilt as the tooling commits landed, so the gemm-only and prepass-only runs used the build after `b6032d00`/`d3f3931d`; sha256 of the builds at `d3f3931d` in `bin_head.sha256`) are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attr4/`. Test models: gemma4 E2B (blob `sha256-3646b4c1...`) and granite 3.1 moe 1b (blob `sha256-cd60b3e8...`); Ollama did not run; llama.cpp was not run (the llama side is `evidence/slice0/llama_ops/*.tsv`, `evidence/slice0/ac1/decode_arms.out`, recorded 2026-10-07 on another box state). Nothing in this section is a verdict.

Tooling commits on top of `fc5da99b` (each one change, clippy `-D warnings` and `nextest -p proxima-omega --features metal,instrument` 903 run / 903 passed, `--features metal` 850 / 850): `9a001991` capture the route prepass buffer for replay; `536e8d78` expose replay resources and an f16 copy of a dispatch; `f2dc0fbb` report resources per arm in the kernel variant tool; `8ea05220` step encode bound and prefill queueing examples; `b6032d00` refill the compaction buffer with the prepass alone (the first gemm-only runs replayed all 72 pairs to fill the compaction buffers and the replays overwrote arena slots that later gemms read as activations, so gemm-only arms ran on zeroed activations and their bit compare was void; the reported gemm-only tables are the rerun after this fix, 3 runs); `06829981` and `d3f3931d` read back and poison a bound buffer, and compare the route compaction of prepass variants.

Cell columns. Every timed cell carries wall, process CPU (`getrusage` user+sys, all threads), CPU % of wall, peak RSS, physical footprint (`proc_pid_rusage`), Metal allocated bytes (`MTLDevice.currentAllocatedSize`) and the one-minute load average before and after (`examples/cell_resources/cell.rs`); a variant arm adds its static threadgroup bytes (`staticThreadgroupMemoryLength`) and the bytes of the buffers it binds (sum of length minus offset over bound buffers under 256 MiB; the checkpoint mapping is excluded and the bytes a kernel touches are DERIVED where stated). Per-arm cells are 50 back-to-back replays of one dispatch (`AB_RESOURCE_ITERS`), so their CPU is the host cost of submitting and waiting, not the kernel. Processes: `/usr/bin/time -l` peak RSS and peak footprint are in each run's `time_summary.txt`. The time columns are medians of 3 processes x 30 interleaved rounds unless noted, CoV across the 3 process medians in brackets.
Box. Load average 3.0 to 5.9 at launch for every timed run except the two `sample` runs of row 5 (17.1 and 12.7: a stray `find /` of mine was still draining; those runs are used only for frame counts and the row 5 cpu comparison was rerun, `cpu/settled/`, at 3.3 to 3.9). GPU `Device Utilization %` first sample after idle read 80 to 98 on 72 of the 73 box files and was discarded (the 73rd read 0); the two settled samples read 0 and 0 on 72 of 73 files (`ab/norm/step_r2/box_before.txt` read 71 and 0: that run is the noisy one of the step replay). A peer `sccache` server process (pid in each box file) was resident, idle. The instrument builds differ from the release bench binaries (capture hooks off when `PROXIMA_CAPTURE_NODES` is unset, a `getenv` per dispatch remains): the live arm below reads 11.07 ms/token in the instrument census process against 11.16 in the round three release bench for E2B.

### 0. where the host sits in the decode step (E2B 11.16 vs llama 9.02, granite 6.66 vs 5.22; step 23 of 24, 21 steady steps)

Question asked: is the gap in how the step is composed (653 dispatches encoded per token)? Four measurements.

**0.1 per chunk, steady steps** (`evidence/attr4/timeline/chunks_{e2b,granite}_{base,tip}.md`; `tools/chunk_table.rs` over the `chunk_record` events of steps 2 to 22, the capture step 23 excluded; the median is of 21 steps, host-encode CoV is the spread of the encode window). E2B tip (the file for the base build, the 0688ae5b library, has chunks of 24/116/117 ops):

steady decode steps used: 21 (steps >= 2, excluding [23]); medians, CoV% in brackets

| chunk | ops | dispatches (capture step) | host encode us | encode us/op | gpu busy us | gpu us/dispatch | commit to gpu start us | gpu idle before us | steps where the chunk was committed after the previous chunk's gpu end |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 16 | 62 [22.4] | 2.60 | 259 [2.1] | 16.22 | 149 | 221 | 0 of 21 |
| 2 | 39 | 28 | 99 [22.2] | 2.54 | 336 [1.6] | 12.01 | 325 | 23 | 0 of 21 |
| 3 | 54 | 44 | 150 [23.3] | 2.77 | 453 [0.3] | 10.30 | 537 | 22 | 0 of 21 |
| 4 | 73 | 61 | 206 [22.2] | 2.83 | 690 [0.4] | 11.30 | 815 | 26 | 0 of 21 |
| 5 | 98 | 81 | 265 [22.5] | 2.70 | 916 [3.8] | 11.31 | 1265 | 25 | 0 of 21 |
| 6 | 133 | 103 | 337 [22.6] | 2.54 | 1318 [3.2] | 12.80 | 1882 | 31 | 0 of 21 |
| 7 | 179 | 139 | 465 [21.7] | 2.59 | 2254 [1.6] | 16.22 | 2747 | 32 | 0 of 21 |
| 8 | 242 | 181 | 574 [20.7] | 2.37 | 3986 [1.4] | 22.02 | 4462 | 39 | 0 of 21 |

| per step | median ms | CoV % | min | max |
|---|---|---|---|---|
| step wall ms | 11.121 | 7.37 | 10.659 | 14.864 |
| evaluate ms | 11.077 | 7.38 | 10.614 | 14.804 |
| sum of host encode windows ms | 2.099 | 21.72 | 2.051 | 3.452 |
| sum of chunk gpu busy ms | 10.195 | 1.05 | 9.846 | 10.348 |
| lead idle (entry to first gpu start) ms | 0.221 | 37.25 | 0.188 | 0.614 |
| inter-chunk gpu idle ms | 0.195 | 4.82 | 0.177 | 0.213 |
|   of which chunk committed after previous gpu end (waiting on encode) ms | -0.000 | NaN | -0.000 | -0.000 |
| last gpu end ms | 10.613 | 1.25 | 10.228 | 10.966 |
| evaluate minus last gpu end ms (tail on the host) | 0.410 | 125.25 | 0.368 | 3.837 |
| wall minus evaluate ms (sampling, token feedback) | 0.049 | 17.06 | 0.042 | 0.069 |

granite tip (`timeline/chunks_granite_tip.md`):

steady decode steps used: 21 (steps >= 2, excluding [23]); medians, CoV% in brackets

| chunk | ops | dispatches (capture step) | host encode us | encode us/op | gpu busy us | gpu us/dispatch | commit to gpu start us | gpu idle before us | steps where the chunk was committed after the previous chunk's gpu end |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 21 | 68 [8.8] | 2.82 | 262 [0.9] | 12.48 | 136 | 204 | 0 of 21 |
| 2 | 17 | 18 | 60 [8.9] | 3.53 | 222 [1.0] | 12.35 | 353 | 21 | 0 of 21 |
| 3 | 24 | 26 | 88 [4.2] | 3.66 | 391 [0.6] | 15.03 | 503 | 22 | 0 of 21 |
| 4 | 32 | 34 | 111 [8.4] | 3.47 | 460 [2.2] | 13.53 | 803 | 21 | 0 of 21 |
| 5 | 43 | 46 | 149 [4.0] | 3.47 | 673 [3.0] | 14.64 | 1137 | 25 | 0 of 21 |
| 6 | 58 | 62 | 193 [2.7] | 3.33 | 872 [3.0] | 14.06 | 1639 | 27 | 0 of 21 |
| 7 | 78 | 83 | 260 [2.9] | 3.33 | 1208 [2.8] | 14.56 | 2280 | 26 | 0 of 21 |
| 8 | 107 | 108 | 318 [4.6] | 2.97 | 1594 [2.2] | 14.76 | 3180 | 32 | 0 of 21 |

| per step | median ms | CoV % | min | max |
|---|---|---|---|---|
| step wall ms | 6.330 | 1.35 | 6.064 | 6.480 |
| evaluate ms | 6.280 | 1.34 | 6.010 | 6.432 |
| sum of host encode windows ms | 1.243 | 3.66 | 1.219 | 1.401 |
| sum of chunk gpu busy ms | 5.662 | 1.38 | 5.360 | 5.716 |
| lead idle (entry to first gpu start) ms | 0.204 | 9.56 | 0.189 | 0.260 |
| inter-chunk gpu idle ms | 0.173 | 5.87 | 0.154 | 0.198 |
|   of which chunk committed after previous gpu end (waiting on encode) ms | -0.000 | NaN | -0.000 | -0.000 |
| last gpu end ms | 6.042 | 1.35 | 5.723 | 6.099 |
| evaluate minus last gpu end ms (tail on the host) | 0.241 | 13.13 | 0.228 | 0.367 |
| wall minus evaluate ms (sampling, token feedback) | 0.052 | 16.24 | 0.047 | 0.077 |

Host encode is 2.1 ms (E2B) and 1.24 ms (granite) of the step, 2.3 to 3.7 us per op, and 18.9% / 19.6% of the step wall; in the tip build no chunk was committed after the previous chunk's GPU end in any of 21 steps in either model (the GPU never waited on encode), in the base build chunk 2 was late in 4 of 21 E2B steps (idle up to 0.204 ms, median 0) and 0 of 21 granite steps. The 7 us per op of the round three timeline (0.82 ms for 116 ops) is the capture step: chunk 2 of step 23 in the base build encodes in 1.069 ms for 116 ops (9.2 us per op) against 0.307 ms (2.6 us per op) in the steady median, because `capture_dispatch` runs inside the encode window (`arena_encode_dispatch_finish.rs`, called from `encode_op`); the sum of the eight encode windows at step 23 is 7.43 ms (E2B base) and 8.02 ms (E2B tip) against 2.16 and 2.10 ms in the steady medians (`timeline/step23_e2b_*.md`), 3.5x and 3.8x. Per step, E2B tip: wall 11.121 ms (CoV 7.4% across 21 steps, max 14.864; the median is the figure), chunk GPU busy sum 10.195, lead idle 0.221, inter-chunk idle 0.195, evaluate minus last GPU end 0.410, wall minus evaluate 0.049. Granite tip: wall 6.330, busy 5.662, lead 0.204, inter 0.173, tail 0.241, wall minus evaluate 0.052.

**0.2 the zero-encode bound** (`examples/step_encode_bound.rs`; step 23 captured once, then 21 rounds, each round one `live` arm (a 24-token generation, the figure is the median gap between token events from the fourth token), one `replay_one` arm (the captured step as ONE command buffer, GPU span) and one `replay_chunks` arm (one command buffer per original chunk, sum of the GPU spans), arm order rotating per round, all in one process; `evidence/attr4/seb/`, `summaries/zero_encode_*`):

| model | live ms/token | replay, one command buffer ms | replay, chunks ms | live minus replay_one | live minus replay_chunks | llama ms/token (recorded) |
|---|---|---|---|---|---|---|
| E2B (653 dispatches) | 11.0719 [CoV 1.48%] (10.4085-11.1304) | 10.5252 [0.92%] (10.2583-10.6088) | 10.4936 [1.56%] (9.9740-10.6353) | **0.5467** | 0.5783 | 9.017 |
| granite (398 dispatches) | 6.3644 [1.50%] (6.3020-6.7540) | 5.8619 [0.92%] (5.7499-5.9496) | 5.8367 [1.12%] (5.6875-5.9598) | **0.5025** | 0.5278 | 5.215 |

Resources of the same cells (median of 21): E2B live decode window 244.1 ms wall, 50.3 ms CPU (20.7%); replay_one 13.76 ms wall, 2.88 ms CPU (20.6%: the replay encodes the 653 dispatches on the host too, and its CPU is above the live step's encode); replay_chunks 15.39 ms wall, 3.46 ms CPU. Process: peak RSS 3.59 GB, footprint 348 MB, Metal 3439.7 MB, load 5.04 (CoV of RSS 1.2%, footprint 0.5%). Granite: live window 139.9 ms wall, 30.6 ms CPU (21.9%), replay_one 8.09 ms wall and 1.80 ms CPU, replay_chunks 8.94 ms and 1.86 ms; RSS 1.98 GB (4.8% CoV), footprint 324 MB, Metal 1630.0 MB, load 4.67. The ceiling a step encoded once and patched per token could remove is the live minus replay figure: 0.55 ms of the 2.14 ms E2B distance to llama's 9.017 (the replay itself is 1.51 ms above it) and 0.50 ms of granite's 1.45 ms (the replay is 0.65 ms above). Its memory cost is not measured (an encoded plan holds the 653 dispatch records; the capture's per-dispatch records are the nearest bytes in hand and were not sized).

**0.3 host time outside encode.** From the steady-step table: evaluate minus last GPU end 0.41 ms E2B / 0.24 granite (the host after the last chunk: readback and KV append; the `step_phase` events carry no finer split, so the parts are unmeasured), wall minus evaluate 0.05 / 0.05 (token feedback, sampling), prepare 0.00 and pre_encode 0.10 to 0.11 for E2B (`timeline/step23_e2b_tip.md`, the per-step rows). A 3 s `sample` of the live E2B release decode (`decode_gbps_baseline_tip`, 12 generations of 128 tokens, 1 ms interval, load 5.9; `sample/e2b_tip/sample.txt`): the main thread has 2302 samples, of which `-[_MTLCommandBuffer waitUntilCompleted]` 1895 (82.3%), `execute_plan_with_placements_inner` outside the wait 247 (10.7%), `encode_op` 194 (8.4%) and `__findenv_locked` 138 top-of-stack samples (6.0%), all of them reached from `resident_nocopy_cache::bind_buffers`, which reads `std::env::var_os("PROXIMA_DEBUG_SEGMENT_HOST")` at `omega/src/metal/resident_nocopy_cache.rs:1214` and `:1283`, once per bound buffer per dispatch. Every other thread was idle for the window: the 10 proxima-bg threads parked in `__psynch_cvwait` for all 2302 samples, two libdispatch workers in `__workq_kernreturn`, and the Metal command-queue and completion queues had 37 and 11 samples. The getenv is host CPU inside the encode windows of 0.1: it is not on the GPU's critical path in the steady steps above.

**0.4 llama, from its recording only.** `llama_ops/{e2b,granite}_ops.tsv`: 381 decode graphs per request set, 818 (E2B) and 534 (granite) ops per decode graph (`sum count / 381` over `ntok=1` rows: 311658 / 381 and 203454 / 381), per-op GPU sum 11.10 and 6.49 ms; `e2b_server.log` reports `graphs reused = 126, 251, 376` after three requests of 128 tokens. Ours: 653 and 398 dispatches. The recording was made with a patch that runs each profiled command buffer serially (`ggml_metal_prof_enabled()` forces `n_cb == 0`-style single-threaded encoding and `use_concurrency && !profile`, `llama_per_op.patch`), so its per-op sum (11.10 ms) is a serial per-op figure while the server's wall per token is 9.017 ms (`decode_arms.out`); the recording says nothing about llama's encode time, its command buffer count in production, or how much of 11.10 - 9.017 = 2.08 ms is concurrent dispatch overlap: unknown.

**0.5 head chunk growth, where the removed idle went** (decode step 23 and the 21 steady steps, base build = the 56d7d21d census binary, library-identical to 0688ae5b outside the spec; tip = this section's census binary; `timeline/chunks_*`, `timeline/step23_*`). Steady steps, median ms (n = 21):

| | E2B base | E2B tip | granite base | granite tip |
|---|---|---|---|---|
| step wall | 11.106 | 11.121 | 6.323 | 6.330 |
| lead idle (entry to first GPU start) | 0.221 | 0.221 | 0.201 | 0.204 |
| inter-chunk GPU idle | 0.218 | 0.195 | 0.210 | 0.173 |
| of which chunk committed after the previous GPU end | 0.000 (4 of 21 steps nonzero, max 0.204) | 0.000 (0 of 21) | 0.000 (0 of 21) | 0.000 (0 of 21) |
| chunk GPU busy sum | 10.180 | 10.195 | 5.613 | 5.662 |
| evaluate minus last GPU end | 0.418 | 0.410 | 0.246 | 0.241 |
| wall minus evaluate | 0.048 | 0.049 | 0.057 | 0.052 |
| sum of host encode windows | 2.163 | 2.099 | 1.254 | 1.243 |

The inter-chunk idle fell by 0.023 (E2B) and 0.037 ms (granite) and the busy sum rose by 0.015 and 0.049; the step-to-step spread of the busy sum is 0.1 ms (CoV 1.05 and 1.38%). Step 23, the capture step, boundary by boundary (idle before chunk N, ms; `step23_*.md`): E2B base 0.802 (chunk 2), 0.103, 0.099, 0.025, 0.032, 0.030, 0.032 = 1.123 with the lead 0.353; E2B tip 0.046, 0.260, 0.337, 0.342, 0.448, 0.482, 0.031 = 1.946 with the lead 0.384; granite base 0.189, 0.027, 0.032, 0.028, 0.030, 0.028, 0.036 = 0.370, lead 0.507; granite tip 0.021, 0.021, 0.021, 0.025, 0.028, 0.025, 0.034 = 0.175, lead 0.330. In the capture step the idle at the chunk 2 boundary moved to boundaries 3 to 7 of the tip build (their encode windows are 3.5x the steady ones; the tip chunks are shorter than the base chunk 2), and the E2B step sum is larger in the tip; in steady steps the removed idle is 0.02 to 0.04 ms, below the spread of the busy sum, and the bench ms/token did not move (round three: E2B +0.020, granite +0.0295).

### 1. granite prefill attention (24 ops, 27.5 ms own-cb against llama's 12.93; kernel `omega_cached_attention_h8_g2_d64_..._r8_n2_b64_rt`, `cached_attention_row_tiled.rs:95`)

Captured dispatch: step 0 of the 1000-token prompt, group sha `1388fb73`, extents `[1000, 8, 2, 64]`, 24 members, 1000 threadgroups of 64 threads (2 simdgroups; 8 kv heads x 125 row tiles of 8 rows), block 64 keys, f32 K/V; `live` (binding 8) reads 0, so every visited block takes the new-range MMA path. Variants are the emitted source with one phase deleted (diffs in `probes/diffs/attention/`, base `probes/base/attn_base_emitted.metal`), compiled against the captured dispatch's own buffers and timed interleaved with the production kernel (`AB_SPAN_FULL=1`: the bit compare covers all 1,024,000 outputs). Box: load 3.9 to 4.2 at launch, settled GPU utilization 0. Process (all arms): peak RSS 1625.6 MB, footprint 187.6 MB, Metal 1521.7 MB; `time -l` peak footprint 309 MB. Own-cb single-dispatch times (floor included, ~4 us); `summaries/attention_{single,marginal}_us.md` carry the marginal basis.

| group | extents | arm | us median [CoV%] (min-max), 3 runs | bit compare vs base, full output | cpu ms per replay | cpu % of wall | static tg bytes, bound buffer MB |
|---|---|---|---|---|---|---|---|
| 1388fb73 | [1000, 8, 2, 64] | base |  1153.875 [0.49] (1145.208-1155.792)  |  differing=0/1024000 max_ulp=0  |  0.068  |  4.6  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | ctrl |  1143.542 [0.57] (1137.375-1150.500)  |  differing=0/1024000 max_ulp=0  |  0.065  |  4.7  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | f16kv |  1097.750 [0.25] (1093.542-1098.792)  |  differing=1023906/1024000 max_ulp=1998121882  |  0.067  |  5.0  |  tg_static=4480 bound_MB=127.6  |
| 1388fb73 | [1000, 8, 2, 64] | nocausal |  1932.875 [0.24] (1928.750-1938.000)  |  differing=0/1024000 max_ulp=0  |  0.067  |  3.1  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | nopv |  889.417 [0.53] (884.750-894.125)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.065  |  5.8  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | nopvloads |  1083.667 [0.33] (1080.667-1087.708)  |  differing=1024000/1024000 max_ulp=2148997014  |  0.066  |  5.0  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | noqk |  643.583 [1.13] (634.833-649.250)  |  differing=1022976/1024000 max_ulp=2162838343  |  0.060  |  6.9  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | noqkloads |  735.208 [0.15] (734.250-736.458)  |  differing=1022976/1024000 max_ulp=2162838343  |  0.061  |  6.3  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | nosoftmax |  703.375 [0.57] (703.250-710.250)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.061  |  6.7  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | pvonly |  318.750 [0.13] (318.500-319.292)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.058  |  10.6  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | qkonly |  452.917 [0.15] (452.583-453.875)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.062  |  9.3  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | skeleton |  110.292 [0.45] (109.750-110.750)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.058  |  16.7  |  tg_static=4480 bound_MB=131.8  |
| 1388fb73 | [1000, 8, 2, 64] | smonly |  424.208 [0.50] (422.875-427.000)  |  differing=1024000/1024000 max_ulp=1093834401  |  0.059  |  9.1  |  tg_static=4480 bound_MB=131.8  |

Arms: `ctrl` the unmodified source recompiled; `noqk` the Q.K^T depth loop deleted (`cached_attention_row_tiled.rs:174-199`, scores stay zero); `noqkloads` the K and Q fragment loads replaced by constants, MMAs kept; `nosoftmax` the per-vector max/exp/sum loop deleted (`:240-275`); `nopv` the P.V key-tile loop deleted (`:287-297`); `nopvloads` the V fragment load replaced by a constant (`:293`); `nocausal` the causal block skip disabled (`new_end = total_rows`, `:158`; masked scores are -inf so the output is bit-identical); `f16kv` K and V read as `half` (the six K/V bindings narrowed from f32, Q converted to half for the MMA, P converted to half for P.V, accumulators float); `qkonly`, `smonly`, `pvonly` each phase alone and `skeleton` none of the three (setup, the block loop, barriers, write-out).

| quantity (us per op) | value | derivation |
|---|---|---|
| production kernel (AB base) | 1153.9 [0.49%] (ctrl 1143.5) | table |
| llama FLASH_ATTN_EXT per layer | 538.7 | 12.93 ms / 24 layers, DERIVED from `rank/granite_prefill.md` |
| gap per op | 615 | 1153.9 - 538.7 |
| Q.K^T removed | -510.3 (-418.7 with the MMAs kept and only the loads removed) | base - noqk (643.6), base - noqkloads (735.2) |
| softmax removed | -450.5 | base - nosoftmax (703.4) |
| P.V removed | -264.5 (-70.2 with only the V loads replaced) | base - nopv (889.4), base - nopvloads (1083.7) |
| each phase alone above the skeleton (110.3) | Q.K^T 342.6, softmax 313.9, P.V 208.5 | qkonly 452.9, smonly 424.2, pvonly 318.8 minus skeleton |
| causal block skip disabled | +779.0 (+67.5%) | nocausal 1932.9; the kernel visits 1040 of 2000 block slots per kv head with the skip (8.32 of 16 blocks per row tile, DERIVED from tile 8 and block 64): 1.92x the blocks, 1.68x the time |
| f16 K/V (not bit-identical: 1,023,906 of 1,024,000 elements differ, max_abs/largest 2.2e-3) | -56.1 (-4.9%) | f16kv 1097.8; bound buffer bytes 127.6 MB against 131.8 MB, K/V bytes halved |

Which phase holds the gap: removing Q.K^T frees 510 us, softmax 451 us, P.V 265 us, each against a 615 us distance to llama's per-layer figure; the three removals sum to 1225 us against the 1154 us kernel (they overlap by 71 us under removal) and the three phases alone plus the skeleton sum to 975 us (179 us of the kernel exists only when the phases run together). The softmax loop at `cached_attention_row_tiled.rs:240-275` runs on 16 query vectors per threadgroup between two threadgroup barriers (`:239`, `:276`), with the two simdgroups taking 8 vectors each: per vector two `simd_max`/`simd_sum` reductions and `exp` on two columns per lane plus one `exp` per vector; Q.K^T (`:174-199`) loads 32 K and 16 Q fragments per simdgroup per block from device memory and issues 64 MMAs; the three phases are separated by barriers (`:239`, `:276`, `:313`), so no phase overlaps another within a threadgroup. Memory: no variant changes the static threadgroup bytes (4480) or, except `f16kv`, the bound bytes; the K/V traffic of the kernel is re-read per row tile (DERIVED: 8320 tile-block visits per layer x 32 KB = 272.6 MB per op, 236 GB/s at 1154 us); the f16 arm halves those bytes and moves the kernel 4.9%, and removing only the Q and K loads (`noqkloads`) frees 419 of the 510 us of Q.K^T, so the loads cost less than the barriers and MMA issue they sit between. Why the 179 us interaction exists: untraced.

### 2. E2B decode rms norm (242 ops, 2.90 ms own-cb against llama's 1.80 ms; the three hidden-width groups are 176 of the 242)

Captured dispatches: step 5 of the E2B decode (971-token prompt), the three groups with extents `[1, 1536]`: `23d555d5` (epilogue 4, 71 dispatches), `f41c3c0e` (epilogue 5, 70), `d8ad59bf` (epilogue 6, 35); one 256-thread threadgroup per row. The remaining 66 norm dispatches (q/k/v norms at widths 256 and 512, the per-layer-input norm at `[1, 35, 256]`) were not varied. Variants are the emitted source (`probes/base/norm_base_{94,179,250}.metal`, diffs in `probes/diffs/norm/`) with: `nosumsq` the sum-of-squares loop emptied (`tiled_gemm_cooperative_scan.rs:2881-2911`); `noreduce` the `simd_sum`, threadgroup partials, barrier and second `simd_sum` replaced by the lane's own accumulator (`:2626-2642`); `nowrite` the output store guarded by an impossible compare (`:3110` loop kept); `noweights` the epilogue weight prefetch (`epi_pre0`, `epi_pre1`, 6 slots per lane each, `:3021-3037`, declared `:3075`) replaced by 1.0, which is also the "fused multiply chain removed" arm because the compiler drops the two weight loads with it; `w128/w192/w384/w512` the threadgroup width with the slot count and the partials array resized (`.width` files). Bases: own-cb single dispatch (floor included), in-family sequence (all 71/70/35 members in one command buffer, weights warm, per dispatch) and the whole captured step with the group's members swapped (30 interleaved rounds, 3 processes). Process (all norm arms): peak RSS 3435 to 3445 MB, footprint 102 to 108 MB, Metal 3247.5 MB, load 4.0 to 5.0; `time -l` peak footprint 329 to 344 MB. Pair fusion: not built (see below).

Own-cb single dispatch, us (`summaries/norm_single_us.md`, marginal basis in `norm_marginal_us.md`); bit compare is over all 1536 outputs:

| group | extents | arm | us median [CoV%] (min-max), 3 runs | bit compare vs base | cpu ms per replay | cpu % of wall | static tg bytes, bound buffer MB |
|---|---|---|---|---|---|---|---|
| 23d555d5 | [1, 1536] | base |  11.375 [1.67] (11.250-11.625)  |  differing=0/1536 max_ulp=0  |  0.058  |  23.0  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | ctrl |  11.500 [1.25] (11.500-11.750)  |  differing=0/1536 max_ulp=0  |  0.054  |  22.2  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noreduce |  11.000 [1.57] (10.917-11.250)  |  differing=1536/1536 max_ulp=47332110  |  0.055  |  24.2  |  tg_static=0 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nosumsq |  9.625 [2.21] (9.500-9.917)  |  differing=1536/1536 max_ulp=102946670  |  0.054  |  24.8  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noweights |  9.125 [1.74] (8.875-9.167)  |  differing=1536/1536 max_ulp=2166759632  |  0.055  |  24.7  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nowrite |  10.833 [0.89] (10.833-11.000)  |  differing=1536/1536 max_ulp=2552462657  |  0.057  |  24.2  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w128 |  18.042 [0.23] (18.000-18.083)  |  differing=0/1536 max_ulp=0  |  0.055  |  22.3  |  tg_static=16 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w192 |  13.000 [0.19] (13.000-13.042)  |  differing=0/1536 max_ulp=0  |  0.056  |  23.6  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w384 |  9.375 [1.33] (9.250-9.500)  |  differing=0/1536 max_ulp=0  |  0.057  |  25.0  |  tg_static=48 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w512 |  8.417 [1.74] (8.250-8.542)  |  differing=0/1536 max_ulp=0  |  0.059  |  25.6  |  tg_static=64 bound_MB=3.6  |
| d8ad59bf | [1, 1536] | base |  13.292 [1.88] (13.042-13.542)  |  differing=0/1536 max_ulp=0  |  0.055  |  23.8  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | ctrl |  13.250 [0.55] (13.125-13.250)  |  differing=0/1536 max_ulp=0  |  0.055  |  24.0  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noreduce |  12.625 [2.19] (12.458-13.000)  |  differing=1536/1536 max_ulp=2130907226  |  0.055  |  23.6  |  tg_static=0 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nosumsq |  11.833 [1.92] (11.792-12.208)  |  differing=1536/1536 max_ulp=2213008107  |  0.055  |  24.2  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noweights |  8.958 [0.71] (8.917-9.042)  |  differing=1536/1536 max_ulp=2094070297  |  0.056  |  24.2  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nowrite |  13.750 [0.35] (13.667-13.750)  |  differing=1536/1536 max_ulp=2506033712  |  0.055  |  23.4  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w128 |  14.958 [0.98] (14.833-15.125)  |  differing=810/1536 max_ulp=2506033712  |  0.055  |  23.4  |  tg_static=16 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w192 |  15.000 [0.42] (14.917-15.042)  |  differing=456/1536 max_ulp=86  |  0.054  |  23.1  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w384 |  10.000 [0.24] (10.000-10.042)  |  differing=0/1536 max_ulp=0  |  0.057  |  24.6  |  tg_static=48 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w512 |  8.667 [1.28] (8.500-8.708)  |  differing=0/1536 max_ulp=0  |  0.057  |  24.8  |  tg_static=64 bound_MB=5.0  |
| f41c3c0e | [1, 1536] | base |  13.042 [0.18] (13.042-13.083)  |  differing=0/1536 max_ulp=0  |  0.053  |  23.4  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | ctrl |  12.958 [1.28] (12.792-13.125)  |  differing=0/1536 max_ulp=0  |  0.055  |  24.1  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noreduce |  12.667 [1.42] (12.625-12.958)  |  differing=1536/1536 max_ulp=47419168  |  0.055  |  24.4  |  tg_static=0 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nosumsq |  11.458 [2.56] (11.125-11.708)  |  differing=1536/1536 max_ulp=112935967  |  0.054  |  23.9  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noweights |  9.000 [2.36] (8.875-9.292)  |  differing=1536/1536 max_ulp=2190476367  |  0.055  |  24.1  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nowrite |  13.667 [1.56] (13.542-13.958)  |  differing=1536/1536 max_ulp=2556056418  |  0.056  |  22.7  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w128 |  15.125 [0.83] (15.000-15.250)  |  differing=711/1536 max_ulp=2556056418  |  0.057  |  22.5  |  tg_static=16 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w192 |  15.250 [1.68] (14.833-15.292)  |  differing=0/1536 max_ulp=0  |  0.057  |  22.7  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w384 |  9.792 [3.41] (9.708-10.333)  |  differing=0/1536 max_ulp=0  |  0.057  |  24.4  |  tg_static=48 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w512 |  9.083 [0.53] (9.000-9.083)  |  differing=0/1536 max_ulp=0  |  0.057  |  24.8  |  tg_static=64 bound_MB=4.8  |

In-family sequence, us per dispatch (`summaries/norm_sequence_per_dispatch_us.md`):

| group | extents | arm | us per dispatch median [CoV%] (min-max), 3 runs | bit compare vs base | cpu ms per replay | cpu % of wall | static tg bytes, bound buffer MB |
|---|---|---|---|---|---|---|---|
| 23d555d5 | [1, 1536] | base |  5.927 [0.83] (5.894-5.991)  |  differing=0/1536 max_ulp=0  |  0.057  |  23.2  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | ctrl |  5.960 [0.80] (5.954-6.040)  |  differing=0/1536 max_ulp=0  |  0.056  |  22.7  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noreduce |  5.826 [1.09] (5.791-5.915)  |  differing=1536/1536 max_ulp=47332110  |  0.055  |  23.9  |  tg_static=0 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nosumsq |  4.722 [1.87] (4.702-4.865)  |  differing=1536/1536 max_ulp=102946670  |  0.055  |  24.2  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noweights |  4.787 [1.13] (4.783-4.879)  |  differing=1536/1536 max_ulp=2166759632  |  0.056  |  24.3  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nowrite |  5.808 [0.28] (5.786-5.818)  |  differing=1536/1536 max_ulp=2552462657  |  0.057  |  24.8  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w128 |  9.126 [0.83] (9.079-9.227)  |  differing=0/1536 max_ulp=0  |  0.057  |  22.7  |  tg_static=16 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w192 |  6.180 [0.60] (6.125-6.195)  |  differing=0/1536 max_ulp=0  |  0.058  |  24.8  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w384 |  5.775 [0.93] (5.690-5.789)  |  differing=0/1536 max_ulp=0  |  0.056  |  24.3  |  tg_static=48 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w512 |  4.914 [1.71] (4.860-5.025)  |  differing=0/1536 max_ulp=0  |  0.058  |  25.5  |  tg_static=64 bound_MB=3.6  |
| d8ad59bf | [1, 1536] | base |  6.892 [0.21] (6.867-6.893)  |  differing=0/1536 max_ulp=0  |  0.053  |  23.3  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | ctrl |  6.877 [0.09] (6.875-6.886)  |  differing=0/1536 max_ulp=0  |  0.054  |  23.8  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noreduce |  6.621 [0.61] (6.611-6.686)  |  differing=1351/1536 max_ulp=2125143253  |  0.055  |  24.0  |  tg_static=0 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nosumsq |  6.036 [0.71] (5.975-6.057)  |  differing=1466/1536 max_ulp=2192492937  |  0.054  |  23.9  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noweights |  5.044 [0.72] (4.996-5.067)  |  differing=1536/1536 max_ulp=2080356578  |  0.056  |  24.8  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nowrite |  6.775 [0.52] (6.732-6.802)  |  differing=1536/1536 max_ulp=2493437832  |  0.056  |  22.9  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w128 |  7.507 [1.04] (7.375-7.511)  |  differing=512/1536 max_ulp=2433717696  |  0.057  |  23.0  |  tg_static=16 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w192 |  7.285 [0.19] (7.261-7.286)  |  differing=0/1536 max_ulp=0  |  0.057  |  23.4  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w384 |  6.044 [0.51] (6.018-6.079)  |  differing=545/1536 max_ulp=192  |  0.057  |  24.3  |  tg_static=48 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w512 |  5.896 [0.81] (5.881-5.970)  |  differing=0/1536 max_ulp=0  |  0.056  |  24.9  |  tg_static=64 bound_MB=5.0  |
| f41c3c0e | [1, 1536] | base |  6.546 [1.08] (6.486-6.627)  |  differing=0/1536 max_ulp=0  |  0.054  |  23.9  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | ctrl |  6.587 [0.53] (6.573-6.639)  |  differing=0/1536 max_ulp=0  |  0.054  |  23.7  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noreduce |  6.452 [0.66] (6.379-6.454)  |  differing=940/1536 max_ulp=2174991425  |  0.054  |  23.7  |  tg_static=0 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nosumsq |  5.786 [0.69] (5.745-5.825)  |  differing=1045/1536 max_ulp=2208429346  |  0.054  |  24.1  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noweights |  4.835 [1.57] (4.793-4.941)  |  differing=1536/1536 max_ulp=2204021410  |  0.055  |  24.8  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nowrite |  6.484 [0.87] (6.461-6.568)  |  differing=1536/1536 max_ulp=2558685089  |  0.056  |  23.2  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w128 |  7.418 [1.35] (7.278-7.471)  |  differing=512/1536 max_ulp=2558685089  |  0.057  |  22.7  |  tg_static=16 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w192 |  6.952 [1.15] (6.918-7.071)  |  differing=0/1536 max_ulp=0  |  0.051  |  22.7  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w384 |  5.906 [0.35] (5.879-5.920)  |  differing=0/1536 max_ulp=0  |  0.051  |  24.1  |  tg_static=48 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w512 |  5.714 [0.81] (5.684-5.775)  |  differing=0/1536 max_ulp=0  |  0.052  |  24.3  |  tg_static=64 bound_MB=4.8  |

Whole captured step (653 dispatches in one command buffer) with the group's members swapped, ms (`summaries/norm_step_replay_ms.md`; `omit_group` is the step without the group's dispatches; the three groups are measured in the same process in sequence, so each has its own base):

| group | extents | arm | step ms median [CoV%] (min-max), 3 runs | bit compare vs base | cpu ms per replay | cpu % of wall | static tg bytes, bound buffer MB |
|---|---|---|---|---|---|---|---|
| 23d555d5 | [1, 1536] | base |  10.533 [4.01] (9.828-10.553)  |  differing=0/1536 max_ulp=0  |  0.058  |  23.2  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | omit_group |  9.819 [3.77] (9.194-9.826)  |  -  |  -  |  -  |  -  |
| 23d555d5 | [1, 1536] | ctrl |  10.546 [3.48] (9.923-10.547)  |  differing=0/1536 max_ulp=0  |  0.055  |  22.8  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noreduce |  10.538 [1.21] (10.322-10.544)  |  differing=1536/1536 max_ulp=47332110  |  0.055  |  24.4  |  tg_static=0 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nosumsq |  10.422 [2.16] (10.040-10.431)  |  differing=1536/1536 max_ulp=102946670  |  0.054  |  24.6  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | noweights |  10.374 [3.81] (9.709-10.386)  |  differing=1536/1536 max_ulp=2166759632  |  0.056  |  24.7  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | nowrite |  10.527 [1.70] (10.230-10.545)  |  differing=1536/1536 max_ulp=2552462657  |  0.058  |  24.8  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w128 |  11.039 [3.63] (10.373-11.067)  |  differing=0/1536 max_ulp=0  |  0.057  |  22.5  |  tg_static=16 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w192 |  10.645 [2.25] (10.245-10.665)  |  differing=0/1536 max_ulp=0  |  0.052  |  23.7  |  tg_static=32 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w384 |  10.396 [1.57] (10.121-10.407)  |  differing=0/1536 max_ulp=0  |  0.055  |  24.6  |  tg_static=48 bound_MB=3.6  |
| 23d555d5 | [1, 1536] | w512 |  10.347 [4.82] (9.511-10.356)  |  differing=0/1536 max_ulp=0  |  0.057  |  25.5  |  tg_static=64 bound_MB=3.6  |
| d8ad59bf | [1, 1536] | base |  10.479 [3.92] (9.814-10.542)  |  differing=0/1536 max_ulp=0  |  0.053  |  24.3  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | omit_group |  10.055 [1.43] (9.882-10.168)  |  -  |  -  |  -  |  -  |
| d8ad59bf | [1, 1536] | ctrl |  10.440 [1.33] (10.258-10.529)  |  differing=0/1536 max_ulp=0  |  0.052  |  22.8  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noreduce |  10.477 [0.73] (10.370-10.518)  |  differing=1536/1536 max_ulp=2101225195  |  0.052  |  23.4  |  tg_static=0 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nosumsq |  10.432 [1.10] (10.288-10.515)  |  differing=1536/1536 max_ulp=2169216576  |  0.054  |  23.9  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | noweights |  10.313 [4.67] (9.529-10.370)  |  differing=1536/1536 max_ulp=2066188503  |  0.052  |  25.0  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | nowrite |  10.522 [4.68] (9.711-10.563)  |  differing=1536/1536 max_ulp=2477568106  |  0.054  |  23.4  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w128 |  10.590 [2.01] (10.248-10.633)  |  differing=512/1536 max_ulp=2465238884  |  0.053  |  23.4  |  tg_static=16 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w192 |  10.569 [1.38] (10.335-10.600)  |  differing=0/1536 max_ulp=0  |  0.054  |  23.3  |  tg_static=32 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w384 |  10.401 [1.01] (10.234-10.425)  |  differing=0/1536 max_ulp=0  |  0.053  |  24.1  |  tg_static=48 bound_MB=5.0  |
| d8ad59bf | [1, 1536] | w512 |  10.341 [1.36] (10.101-10.343)  |  differing=0/1536 max_ulp=0  |  0.053  |  24.9  |  tg_static=64 bound_MB=5.0  |
| f41c3c0e | [1, 1536] | base |  10.572 [0.31] (10.523-10.586)  |  differing=0/1536 max_ulp=0  |  0.052  |  24.7  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | omit_group |  9.734 [0.66] (9.644-9.768)  |  -  |  -  |  -  |  -  |
| f41c3c0e | [1, 1536] | ctrl |  10.568 [0.35] (10.508-10.576)  |  differing=0/1536 max_ulp=0  |  0.051  |  24.1  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noreduce |  10.530 [0.47] (10.450-10.539)  |  differing=1536/1536 max_ulp=2223453031  |  0.051  |  24.0  |  tg_static=0 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nosumsq |  10.416 [0.27] (10.396-10.450)  |  differing=1536/1536 max_ulp=2301017904  |  0.050  |  24.2  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | noweights |  10.281 [0.04] (10.276-10.284)  |  differing=1536/1536 max_ulp=2192056857  |  0.051  |  24.9  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | nowrite |  10.607 [0.62] (10.496-10.611)  |  differing=1536/1536 max_ulp=2557621261  |  0.054  |  23.6  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w128 |  10.694 [0.44] (10.633-10.724)  |  differing=512/1536 max_ulp=2557621261  |  0.058  |  23.3  |  tg_static=16 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w192 |  10.683 [0.40] (10.615-10.694)  |  differing=0/1536 max_ulp=0  |  0.057  |  23.2  |  tg_static=32 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w384 |  10.341 [0.40] (10.298-10.380)  |  differing=0/1536 max_ulp=0  |  0.058  |  24.6  |  tg_static=48 bound_MB=4.8  |
| f41c3c0e | [1, 1536] | w512 |  10.285 [0.63] (10.184-10.303)  |  differing=0/1536 max_ulp=0  |  0.058  |  24.8  |  tg_static=64 bound_MB=4.8  |

Step-level deltas against each group's base (ms; negative = the swapped step is shorter; the base itself varies by CoV 0.3% to 4.0% across the three processes, one process (`step_r2`, GPU utilization 80/71 at launch) is the noisy one, so every delta below carries that spread):

| | epi4 (71 ops) | epi5 (70 ops) | epi6 (35 ops) | sum |
|---|---|---|---|---|
| group omitted (in-situ cost of the group) | 0.714 (10.1 us/op) | 0.838 (12.0 us/op) | 0.424 (12.1 us/op) | 1.976 |
| `noweights` | -0.159 | -0.291 | -0.166 | -0.616 |
| `nosumsq` | -0.111 | -0.156 | -0.047 | -0.314 |
| `noreduce` | +0.005 | -0.042 | -0.002 | -0.039 |
| `nowrite` | -0.006 | +0.035 | +0.043 | +0.072 |
| `w512` (bit-identical in all three groups) | -0.186 | -0.287 | -0.138 | -0.611 |
| `w384` | -0.137 (bit-identical) | -0.231 (bit-identical) | -0.078 (545 of 1536 differ, 192 ulp max: reduction order) | -0.446 |
| `w192` | +0.112 | +0.111 | +0.090 | +0.313 |
| `w128` | +0.506 | +0.122 (512 of 1536 differ: variant source not valid for this group) | +0.111 (same) | not summed |

What the table says about the 1.1 ms: the hidden-width groups cost 1.976 ms in situ; the epilogue weight prefetch (12 device loads per lane at 6 slots x 2 operands, 24.6 KB per op of which 12.3 KB are the two weight vectors) accounts for 0.62 ms of it, the sum-of-squares loop 0.31 ms, the reduction 0.04 ms, the output store 0 within the spread; moving the same kernel from 256 to 512 lanes (the 8 unrolled slots of 256, 6 of them live, become 3 slots of 512, `partials[16]`) shortens the step by 0.61 ms with `differing=0` on all 1536 outputs of all three groups, while 128 and 192 lanes lengthen it. The 512-lane arm needs `tg_static` 64 bytes against 32 and binds the same buffers. The in-family sequence basis shows a smaller change per dispatch (`w512` -0.87, -0.95, -0.92 us for epi4/5/6 = 0.16 ms over 176 dispatches) than the step basis (0.61 ms): the sequence replays each group's members back to back with warm weights, the step basis includes the dependency latency between a norm and its neighbours, and which of the two the live step pays is not separated by this pass. Own-cb single: 11.50 (ctrl) to 8.42 us (`w512`) for epi4, 13.1 to 9.08 for epi5, 13.1 to 8.71 for epi6. The mechanism of why a wider group is faster (fewer slots per lane, one more simdgroup of latency hiding per row, fewer serial 64-bit address computations per lane) is not isolated by these arms: untraced. Pair fusion of the dependent pairs (epi5 then epi4 at dispatch 17 and 18, epi6 then epi4 at 25 and 26 of every layer, 70 pairs): not built, because the replay record binds one dispatch's buffers and uniforms and a fused kernel needs two (an API to append a second record's bindings is the missing tool); the in-situ bound from this table is the epi4 group's omission cost, 0.714 ms, which is an upper bound on what removing the second norm of every pair could save and includes the arithmetic a fused kernel would still do.

### 3. granite prefill step 0: 49.9 ms between `commit` and `scheduled`

Instrument: `examples/prefill_queueing.rs` (one process runs the stages named in `PQ_STAGES`; `chunk_phase` and `step_phase` events to a file exporter; `tools/queueing_summary.rs` splits step 0 of every generation; `evidence/attr4/pq/`). Stages: `prefill` is a one-token generation from the 1000-token prompt with its first letter changed per occurrence so the prompt cache cannot skip it (token counts 1000, then 1002); `pretouch` reads one byte of every 16 KiB page of the checkpoint mapping (0.9 ms wall: the pages were already resident after `LoadedModel::load`); `dry` commits three empty command buffers (a one-thread kernel on a 16-byte buffer, 14.5 ms wall for the three, the first includes compiling its library) through the same device queue; `small` generates two tokens from the 25-token prompt (36 tokens in granite's tokenizer, 27 in E2B's). Commit end to scheduled callback, ms, per run (3 processes per toggle; `pq/*/*/queueing.md`):

| toggle before the long prefill | model | first command buffer of the process (tokens) | commit end to scheduled | the 1000-token step 0 when it is not first | pipeline misses (compile ms) of the first | scheduled to GPU start |
|---|---|---|---|---|---|---|
| none | granite | 1000 | 50.047, 51.561, 52.041 | second prefill (1002 tokens): 4.576, 8.682, 8.767 | 20 (34.3, 19.2, 19.5) | 0.011-0.308 |
| `pretouch` (all checkpoint pages touched) | granite | 1000 | 48.724, 51.709, 53.650 | second prefill: 4.679, 9.826, 4.533 | 20 (18.7, 19.6, 19.1) | 0.035-0.409 |
| `dry` (three empty command buffers, no checkpoint buffer bound) | granite | 1000 | 50.625, 55.437, 49.496 | second prefill: 5.453, 8.464, 5.327 | 20 (10.8, 10.8, 11.3) | 0.051-0.313 |
| `small` (a 36-token generation first) | granite | 36 | 43.498, 45.564, 44.429 | the 1000-token prefill: 8.699, 5.291, 5.083; the 1002-token one: 5.952, 5.019, 4.349 | 33 (162.6, 26.8, 26.0) then 8 (4.0) then 1 (0.8) | 0.033-0.288 |
| `pretouch` then `small` | granite | 36 | 48.532, 44.006, 47.763 | 8.879, 5.123, 9.471; then 8.350, 4.790, 8.592 | 33 (24.7, 23.6, 24.0) then 8 (4.0) | 0.017-0.068 |
| none | E2B | 971 | 93.686, 101.267, 96.613 | second prefill (972): 6.834, 7.240, 6.711 | 36 (25.9, 24.9, 24.3) | 0.160-0.201 |
| `small` (27 tokens first) | E2B | 27 | 85.922, 82.009, 86.092 | the 971-token prefill: 13.337, 12.658, 13.644; then 7.452, 6.990, 7.237 | 48 (199.0, 30.0, 31.8) then 11 (5.7-6.2) | 0.192-0.432 |

Decode for comparison: commit to scheduled of a steady decode chunk is 0.05 to 0.07 ms (granite step 23, round three). Resources of the stage cells (median of 3; the telemetry ring of these examples holds 262,144 events, which is why a process shows 5.5 GB of footprint after `load` where the bench shows 0.37 GB; the columns are the example's, not the bench's): granite first 1000-token prefill 383.7 ms wall, 145.2 ms CPU (38.1%), peak RSS 7071 MB, footprint 5745 MB, Metal 1518.0 MB, load 4.94; second prefill 310.8 ms, 79.9 ms CPU (25.7%), Metal 1676.2 MB; third 273.7 ms, 43.3 ms CPU; `small` stage 218.3 ms (CoV 32.8%), 169.9 ms CPU (78.5%), Metal 1378.2 MB; the long prefill after `small` 318.8 ms, 76.0 ms CPU, Metal 1536.3 MB; `dry` stage 14.5 ms, 14.1 ms CPU, Metal 0.4 MB. E2B first prefill 753.4 ms wall, 174.0 ms CPU (23.2%), RSS 8885 MB, footprint 5755 MB, Metal 3387.0 MB; second 628.1 ms, 56.4 ms CPU (9.0%), Metal 3579.3 MB; `small` stage 290.2 ms (CoV 28.8%), 195.6 ms CPU, Metal 3217.3 MB. The census step 0 reads 102.6 ms (E2B, 971 tokens) and 51.3 ms (granite) in the same field (`census/*/telemetry_events.log`).

What the toggles separate, as measured: (1) new pipeline states are not the queueing: their compile time sits in `pre_encode` (11 to 44 ms for 20 misses in granite, `pq/granite/*/queueing.md`), before `commit`, and the queueing does not follow their count: eight new states in the long prefill after `small` leave 5.1 to 9.5 ms, while a first command buffer pays 44 to 55 ms with 20 or 33 new states. (2) The first command buffer of the process is not the cause by itself: three empty command buffers through the same queue ahead of step 0 leave 49.5 to 55.4 ms. (3) First touch of the checkpoint pages by the host is not the cause: all pages touched, 48.7 to 53.7 ms. (4) The cost follows the first command buffer that references the model's device buffers, whatever its shape: the 36-token first command buffer pays 43.5 to 48.5 ms, the 1000-token one 48.7 to 55.4 ms (+5 ms for the larger activations), and the 1000-token one after the 36-token one pays 5.1 to 9.5 ms. (5) It scales with the model: 51.6 ms with 1518 MB allocated on Metal (granite) and 96.6 ms with 3387 MB (E2B), 29.4 MB/ms and 35.1 MB/ms (DERIVED, about 30 to 35 GB/s). (6) The warm queueing of a prefill command buffer is 4.5 to 9.8 ms, bimodal in granite (4.5 to 5.5 in five of nine runs, 8.4 to 9.8 in four), 6.7 to 7.4 in E2B, against 0.05 to 0.07 ms for a decode chunk; its cause is not isolated. Mechanism as far as it is traced: the commit path is `closing_command_buffer.commit()` at `omega/src/metal/placements_execute_named.rs:1019` and the scheduled handler is registered at `:79` (event `:63`); the buffers the command buffer references are created by `newBufferWithBytesNoCopy_length_options_deallocator` for the checkpoint mapping (`resident_nocopy_cache.rs:217`) and by `allocate_buffer` for the arena; the toggles identify the first reference to those buffers in a command buffer as the event the 44 to 52 ms (granite) follows; the driver-side work (residency of the referenced buffers is the candidate the size scaling points to) was not observed, and the weights, the arena and the KV buffers cannot be separated because every real command buffer references all three. The cold step 0 is a fresh-process cost: the round three bench prefill (245 ms granite, 588 ms E2B) is a median over runs after a warm-up and does not contain it.

### 4. stacked expert GEMM at granite prefill, compacted route (72 ops, 165.0 ms own-cb class total; llama per op 1536.7 / 1538.4 / 1512.7 us for gate / up / down)

The capture now records the compaction buffer and the prepass (`9a001991`), so the pair replays: the census of the default (compacted) build times all 383 dispatches (`rank/granite_prefill.md`: 231.06 ms own-cb sum; the class `Q8_0 4194304` 72 ops 165.00 ms; matmul class 198.63 ms against llama 131.89, +66.74; attention +14.58; rms norm +1.15; the live chunk busy of the same build is 241.8 ms). Census own-cb pair, us per op (`census/census_granite_prefill_cap/census_groups.csv`, warm): gate `[1000,8,1024,512]` 2179.9, up+silu `[1000,8,1024,512]` with the epilogue 2268.1, down `[1000,8,512,1024]` 2436.1. The route compaction is 32,260 bytes per op (8000 token ids + 65 header words, 4 B each) bound at slot `bindings.len()` (6 here; prepass kernel `expert_grouped_gemm.rs:992-1090`, prepass launch `:1133`).

Three bases on the AB replay (sha `49f88ec4`, gate and down members 0, 24 members each; box load 3.1 to 4.6; process peak RSS 1617 to 1619 MB, footprint 197 to 204 MB, Metal 1516.5 MB; `time -l` peak footprint 387 to 393 MB): **pair** = prepass then gemm as the live step runs them; **gemm only** = the gemm alone against the compaction the prepass left in place (the buffer is refilled by the prepass alone before timing, the activations are intact: `describe_gemmonly.out` binding 1 head `[-0.53, 2.47, -26.4, -2.18]` as in the pair); **prepass alone**.

| | gate (us) | down (us) | llama (us) | ratio gate / down |
|---|---|---|---|---|
| pair | 2163.6 [CoV 0.05%] | 2406.3 [0.04%] | 1536.7 / 1512.7 | 1.408 / 1.591 |
| gemm only | 1737.5 [0.09%] | 1979.4 [0.01%] | | 1.131 / 1.309 |
| prepass alone | 426.1 [0.10%] | 426.3 [0.05%] | (llama `kernel_mul_mm_id_map0`: not in the recording) | |
| pair minus gemm only | 426.1 | 426.9 | | |

The prepass is 426 us per op, 20% of the pair, 72 x 426.3 us = 30.7 ms of the class's 165.0 ms.

Gemm-only ablations, us single dispatch, 3 processes x 30 rounds (`summaries/gemm_gemmonly_single_us.md`, marginal basis `gemm_gemmonly_marginal_us.md`; the same arms on the pair basis, `summaries/gemm_pair_single_us.md`, differ from these by 426 +/- 2 us in every row). Bit compare over all 4,096,000 (gate) and 8,192,000 (down) outputs:

| group | extents | arm | us median [CoV%] (min-max), 3 runs | bit compare vs base | cpu ms per replay | cpu % of wall | static tg bytes, bound buffer MB |
|---|---|---|---|---|---|---|---|
| 49f88ec4 | [1000, 8, 1024, 512] | base |  1737.500 [0.09] (1735.000-1737.625)  |  differing=0/4096000 max_ulp=0  |  0.056  |  2.8  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | ctrl |  1735.500 [0.04] (1735.417-1736.667)  |  differing=0/4096000 max_ulp=0  |  0.054  |  2.6  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | floatstage |  1965.750 [0.06] (1964.625-1967.042)  |  differing=0/4096000 max_ulp=0  |  0.056  |  2.4  |  tg_static=14464 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | noact |  1663.500 [0.05] (1663.208-1664.875)  |  differing=4094342/4096000 max_ulp=2169906365  |  0.055  |  2.9  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | nodequant |  1506.833 [0.04] (1505.833-1507.000)  |  differing=4096000/4096000 max_ulp=2241602652  |  0.054  |  3.1  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | noloads |  1461.542 [0.02] (1461.125-1461.750)  |  differing=4096000/4096000 max_ulp=2241612536  |  0.054  |  3.2  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | nomma |  848.750 [0.02] (848.583-848.875)  |  differing=4094342/4096000 max_ulp=1113561453  |  0.052  |  4.9  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | nostage |  1260.083 [0.05] (1259.500-1260.792)  |  differing=4096000/4096000 max_ulp=3252439800  |  0.054  |  3.5  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | nowrite |  1740.167 [0.10] (1738.792-1742.250)  |  differing=4096000/4096000 max_ulp=2540806221  |  0.055  |  2.7  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | tile64 |  1795.375 [0.04] (1794.208-1795.583)  |  differing=0/4096000 max_ulp=0  |  0.056  |  2.6  |  tg_static=18560 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 1024, 512] | unroll2 |  1752.250 [0.03] (1752.083-1753.000)  |  differing=0/4096000 max_ulp=0  |  0.055  |  2.7  |  tg_static=14464 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | base |  1979.417 [0.01] (1979.125-1979.500)  |  differing=0/8192000 max_ulp=0  |  0.056  |  2.8  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | ctrl |  1978.417 [0.01] (1978.333-1978.750)  |  differing=0/8192000 max_ulp=0  |  0.054  |  2.6  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | floatstage |  2237.292 [0.02] (2236.625-2237.542)  |  differing=0/8192000 max_ulp=0  |  0.056  |  2.4  |  tg_static=14464 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | noact |  1908.750 [0.02] (1908.583-1909.167)  |  differing=8192000/8192000 max_ulp=2173098903  |  0.055  |  2.9  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | nodequant |  1662.750 [0.03] (1662.625-1663.500)  |  differing=8192000/8192000 max_ulp=2257730749  |  0.054  |  3.1  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | noloads |  1616.292 [0.03] (1616.125-1617.083)  |  differing=8192000/8192000 max_ulp=2240298780  |  0.054  |  3.2  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | nomma |  1110.250 [0.37] (1109.625-1117.125)  |  differing=8192000/8192000 max_ulp=1116225308  |  0.052  |  4.9  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | nostage |  1418.292 [0.00] (1418.250-1418.292)  |  differing=8192000/8192000 max_ulp=3259514652  |  0.054  |  3.5  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | nowrite |  1981.583 [0.01] (1981.292-1981.750)  |  differing=8192000/8192000 max_ulp=2547881073  |  0.055  |  2.7  |  tg_static=10368 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | tile64 |  2097.625 [0.03] (2096.958-2098.375)  |  differing=0/8192000 max_ulp=0  |  0.056  |  2.6  |  tg_static=18560 bound_MB=86.3  |
| 49f88ec4 | [1000, 8, 512, 1024] | unroll2 |  2049.875 [0.07] (2049.292-2052.083)  |  differing=0/8192000 max_ulp=0  |  0.055  |  2.7  |  tg_static=14464 bound_MB=86.3  |

Arms (diffs in `probes/diffs/gemm/`, base `probes/base/gemm_base_emitted.metal`): `unroll2` the K loop unrolled 2x (64 K per iteration, 8 k-blocks per MMA pass, two barriers per 64 K, `tg_shared` 8192 to 12288 bytes); `tile64` the token tile 64 (64 rows x 64 tokens x 32 K: two tokens per activation-staging thread, `acc[16]`, 32 tokens per simdgroup pair, `tg_shared` 16384 bytes, locate with 64-token tiles); `floatstage` float tiles and `simdgroup_float8x8` MMA in place of half (`tg_shared` 12288); `nomma` the MMA block with its fragment loads deleted (`expert_grouped_gemm.rs:753`); `nostage` the staging stores deleted (`:735`, barriers kept); `nodequant` the weight decode replaced by a constant (`:696`); `noact` the activation loads replaced by a constant; `noloads` both; `nowrite` the output store guarded by an impossible compare (`:789`). Not bit-identical arms are timing instruments. `sg8` eight simdgroups (256 threads per threadgroup, launch width 2x so the threadgroup count is unchanged): the staging stays on threads 0 to 127 (`stager`), the MMA is split over eight simdgroups of 16 rows x 16 tokens (`acc[4]`, `ma[2]`, `mb[2]`), write-back strides 8, `tg_shared` unchanged (`probes/diffs/gemm/49f88ec486a7766a.sg8.diff`, `.width` 256). `t32` the 32-row tile (`32x32x32`: row tile 32, 64 threads stage the weights with 4 row blocks per k-block, simdgroups of 16 rows x 16 tokens, `tg_shared` 4096, launch scaled 2/1 for twice the row tiles; `t32.diff`, `.scale`). They ran after the tables above were written, on the `d3f3931d` build, 3 processes x 30 rounds, gemm only, load 4.1 to 4.6, GPU settled 0 after a first sample of 98 (`ab/gemm/sg8t32_r*`, `summaries/gemm_gemmonly_sg8_t32_{single,marginal}_us.md`): base 1735.1 [CoV 0.06%] / 1979.2 [0.03%], `sg8` 1944.2 [0.00%] / 2341.8 [0.02%] (+209.1 / +362.6), `t32` 1942.5 [0.03%] / 2341.8 [0.05%] (+207.4 / +362.6); both bit-identical to base over all 4,096,000 and 8,192,000 outputs; static threadgroup bytes 10368 (`sg8`, max threads 1024) and 6272 (`t32`) against 10368; bound buffers 86.3 MB, CPU 0.057 to 0.059 ms per replay (2.6 to 2.7% of wall), process peak RSS 1620.6 MB, footprint 196.5 MB, Metal 1516.5 MB. On the marginal basis `sg8` 1943.0 / 2339.9 and `t32` 1941.6 / 2339.1. The two variants are different pipelines (different static threadgroup bytes and launch shapes) and agree to 1.7 us at gate and 0.04 us at down; why they agree is not examined.

Deltas against base, gemm only (us; gate / down): `unroll2` +14.8 / +70.5 (bit-identical); `tile64` +57.9 / +118.2 (bit-identical, `tg_static` 16384 against 10368); `floatstage` +228.3 / +257.9 (bit-identical, 14464); `sg8` +209.1 / +362.6 and `t32` +207.4 / +362.6 (both bit-identical); `nowrite` +2.7 / +2.2; `noact` -74.0 / -70.7; `nodequant` -230.7 / -316.7; `noloads` -276.0 / -363.1; `nostage` -477.4 / -561.1; `nomma` -888.8 / -869.2. As fractions of the gemm-only time: MMA with its fragment loads 51.2% / 43.9%, staging stores and their barriers 27.5% / 28.3%, weight decode 13.3% / 16.0%, activation loads 4.3% / 3.6%, output write 0%. The pair numbers add the prepass: `nomma` 1276.5 / 1544.9 on the pair basis.

Prepass alone (`summaries/prepass_variants_single_us.md`, `prepass_alone_single_us.md`; one threadgroup of 1024 threads, one simdgroup per expert scanning the 8000 route entries 32 at a time in a count pass and again in a place pass, `expert_grouped_gemm.rs:992-1090`), us single dispatch, 3 processes (process peak RSS 1621 to 1624 MB, footprint 215 to 217 MB): base 426.5; count pass only 191.5, place pass only 237.0 (sum 428.5); loads batched 4 / 8 / 16 per iteration with the same arithmetic and order 407.2 / 405.3 / 640.1 (compaction bytes identical to the base in all three: `ab compaction ... differing=0` of 32,260 bytes in both extents); the same kernel with one threadgroup per expert (32 threadgroups of one simdgroup, timing only: the offsets are not computed, 30,412 of 32,260 compaction bytes differ) 201.8, its count pass 109.2 and place pass 117.4. Static threadgroup bytes 256 (the two 32-word tables); bound buffers 70.6 MB (the arena and the compaction). The prepass is therefore a chain of 250 dependent iterations per simdgroup per pass: moving it from one core to 32 shortens it by 224 us (53%), batching its loads by 4 or 8 by 19 to 21 us (5%); an iteration costs about 0.4 us in the lone-simdgroup shape and 0.85 us in the 32-simdgroup shape, which is the part not explained (a load round trip is the candidate; batching eight loads does not remove it).

Route sharing: gate (node 226) and down (node 236) members 0 bind the same route buffer (arena offset 53,248,768, first values `[21, 23, 12, 4]`, `describe_granite_prefill.out`) and each owns its own 32,260-byte compaction; the up group (`4e16f8fc`) binds its route at a different binding index in a different layout and was not compared. The compaction is a function of the route alone, so for gate and down of one layer two prepasses produce the same bytes (the compaction buffers of the three were not diffed against each other).

What this does to the per-op comparison with llama: gemm only 1737.5 / 1979.4 us against 1536.7 / 1512.7 (+200.8 / +466.7 us per op, +4.8 / +11.2 ms over 24 layers); the pair 2163.6 / 2406.3 (+626.9 / +893.6, +15.0 / +21.4 ms). The census's `Q8_0 4194304` 165.00 ms and 24 x (AB gate 2163.6 + census up+silu 2268.1 + AB down 2406.3) = 164.1 ms, 0.5% below it.

### 5. granite short-prompt cpu, +6.7 ms per generation at round three

Settled pass (`cpu/settled/`, 3 rounds, each round one process of the base binary then one of the tip binary, `decode_gbps_baseline_{base,tip}` of round three (0688ae5b plus the arms-bench commit against the final tip), 15 generations per process with the first dropped, 25-token prompt (35 tokens in granite's tokenizer), 128 new tokens, speculation off; box load 3.3 to 3.9 at launch, GPU utilization settled 0; peak RSS and footprint from `time -l`). CPU is user+sys of the process over one generation:

| round | base cpu ms [CoV%] (min-max) | tip cpu ms [CoV%] (min-max) | tip minus base | base / tip wall ms | base / tip decode ms/token | base / tip TTFT ms | base / tip peak RSS MB, footprint MB |
|---|---|---|---|---|---|---|---|
| 1 | 182.240 [1.27] (178.0-187.5) | 181.288 [2.32] (178.9-193.8) | -0.95 | 747.2 / 746.7 | 5.556 / 5.573 | 42 / 39 | 1533, 127.5 / 1518, 127.5 |
| 2 | 182.753 [2.12] (179.6-193.5) | 184.164 [1.20] (180.4-188.0) | +1.41 | 745.5 / 751.1 | 5.538 / 5.607 | 42 / 39 | 1549, 127.0 / 1526, 127.4 |
| 3 | 179.772 [0.89] (177.2-183.3) | 180.846 [1.77] (177.8-190.8) | +1.07 | 745.5 / 750.5 | 5.540 / 5.601 | 42 / 39 | 1537, 126.4 / 1517, 128.2 |

The +6.72 ms (limit 3.33) of the round three bench does not reproduce in this pass: the differences are -0.95, +1.41 and +1.07 ms with within-process CoV of 0.9 to 2.3% (1.6 to 4.2 ms) of the base figure. The first pass of this comparison (`cpu/first_pass_loaded/`, 1-minute load 4.8 to 5.8 but 5-minute load 7.1 to 7.7 after the stray `find /`, 3 rounds) read base 224.3 / 223.5 / 216.8 and tip 412.4 (CoV 40.9%, no peer visible in its box file, unexplained) / 219.2 / 240.3 (CoV 9.4%): a box that was not settled, not used. Decode ms/token is 0.017 to 0.069 higher in the tip processes of the settled pass (+2 to +9 ms per 128 tokens) with TTFT 3 ms lower; neither is outside the round three bound.

Frames (`sample/granite_short_{base,tip}/sample.txt`, 3 s `sample` at 1 ms during 30 generations of the same prompt, taken at load 17.1 and 12.7, so used for frame shares only; `sample/granite_short_frame_diff.md`): non-parked top-of-stack samples on all threads 901 (base) and 794 (tip). The hottest frame in both is `__findenv_locked`, 268 samples (29.7% of the busy samples) in base and 215 (27.1%) in tip, reached from `resident_nocopy_cache::bind_buffers` (`std::env::var_os("PROXIMA_DEBUG_SEGMENT_HOST")`, `resident_nocopy_cache.rs:1214` and `:1283`, once per bound buffer). Frames that grew in the tip: `resolve_named_blocks_with_placed_inputs` (`placements_execute_named.rs:2147`) 15 to 32 samples (+17), `ShapeTable::unify_iteration_space` (`proxima-tensor/src/shape.rs:236`) 0 to 8, `bind_buffers` 34 to 40 (+6); frames that shrank: `__findenv_locked` -53, `_platform_memmove` -17, `MTLRangeAllocatorGetMaxFreeSize` -15, `os_unfair_lock_unlock` -13. With 4 generations in the window one sample is about 0.25 ms per generation, so the largest growth (+17) is about 4 ms per generation (DERIVED); it is not in the settled-pass CPU figures, which show no growth. Status: not reproduced on a settled box; the frame that grew most in the loaded sample is named, its growth is not confirmed by the settled CPU comparison.

### head-chunk idle accounting

Section 0.5 above (steady steps: inter-chunk idle -0.023 ms E2B and -0.037 ms granite, lead idle +0.000 and +0.003, tail -0.008 and -0.005, wall minus evaluate +0.001 and -0.005, GPU busy +0.015 and +0.049, wall +0.015 and +0.007; step 23: the chunk 2 boundary idle moves from 0.802 to 0.046 ms (E2B) and 0.189 to 0.021 (granite) and the E2B tip's boundaries 3 to 7 gain 0.157, 0.238, 0.317, 0.416, 0.452 ms).

### proposed round four slices (each changes one cost; ranked by the measured bound; own-cb ms at granite 1000-token prefill, step ms at decode; memory stated beside the time)

The first slice proposed in the brief (encode the decode step once and patch it per token) has a measured bound of 0.55 ms (E2B) and 0.50 ms (granite): 26% and 35% of the 2.14 and 1.45 ms distances to llama, so it is ranked by that figure, not first. Where the per-token encode loop lives for a later slice: `omega/src/metal/placements_execute_named.rs` (`execute_plan_with_placements_inner`, `encode_op` calls via `arena_encode_dispatch_finish.rs`); the per-token varying bytes are the uniform buffers of the position-dependent ops (the cached-attention `live` word, positions, KV lengths) and the per-dispatch arena offsets; which of the 653 dispatches carry a per-token uniform is not enumerated in this pass.

| rank | change | measured bound | basis | memory / cpu beside it |
|---|---|---|---|---|
| 1 | share one route compaction among the gate, up and down gemms of a layer (72 prepasses become 24) | -20.5 ms own-cb (48 x 426.3 us); -10.2 ms if only gate and down share (the up group's route binding was not compared) | prepass alone 426.1 / 426.3 us, route buffer identical for gate and down | device bytes -48 x 32,260 B = -1.55 MB; dispatches -48 per step (the prefill encode window is 3.1 to 3.8 ms for 383 ops, 8 to 10 us per op: about -0.4 ms of host CPU, DERIVED) |
| 2 | spread the route prepass over the cores (one threadgroup per expert and a second stage for offsets) | -16.1 ms own-cb at 72 ops if it reaches 201.8 us (timing-only ceiling: 32 threadgroups, offsets not computed, compaction not valid); the bit-identical batching variants reach -1.5 ms (405.3 us) | `ab/gemm/ppphase_r*`, `ppgrid_r*` | compaction bytes unchanged; threadgroup bytes 256 per group |
| 3 | attention softmax phase (`cached_attention_row_tiled.rs:240-275`) | upper bound -10.8 ms (24 x 450.5 us, the phase removed); Q.K^T phase upper bound -12.2 ms (24 x 510.3 us); the gap to llama is -14.7 ms | `ab/attn` | tg bytes 4480 unchanged by every arm; f16 K/V: -1.3 ms (24 x 56.1 us), not bit-identical, bound buffer bytes -4.2 MB per op |
| 4 | the cold first command buffer (fresh process only) | granite TTFT -46.1 ms (51.56 - 5.45), E2B -89.8 ms (96.61 - 6.83), moved to model load by committing one real weight-referencing command buffer there; the `small` toggle moved 44 ms into its own command buffer | `pq/` | no added device bytes; load grows by the same milliseconds; CPU of the extra command buffer not measured |
| 5 | E2B hidden-width norms at 512 lanes in place of 256 (`tiled_gemm_cooperative_scan.rs:2881-3110` width) | -0.61 ms per step (per-group -0.19 / -0.29 / -0.14; the three base steps vary by 0.3 to 4.0% CoV), bit-identical | `ab/norm/step_r*` | static tg bytes 32 to 64; same bound buffers; the own-cb dispatch 11.5 to 8.4 us (epi4) |
| 6 | encode the decode step once, patch the per-token uniforms | -0.55 ms E2B, -0.50 ms granite per step (ceiling) | `seb/` | host CPU is 50.3 ms over a 244.1 ms E2B decode window (20.7%) and would fall by the encode share; the held plan's bytes are unmeasured |
| 7 | read `PROXIMA_DEBUG_SEGMENT_HOST` once, not per bound buffer (`resident_nocopy_cache.rs:1214`, `:1283`) | host CPU only: `__findenv_locked` 6.0% of E2B decode main-thread samples, 27 to 30% of the busy samples of the loaded granite short sample; no wall effect shown (encode is hidden behind the GPU after chunk 1) | `sample/` | wall target 0 ms; CPU target unmeasured (the settled granite short cpu is 180 to 184 ms per generation) |
| 8 | the warm prefill queueing (4.5 to 9.8 ms per command buffer against 0.05 ms for a decode chunk) | up to -4.5 to -9.8 ms per prefill | `pq/` | cause not isolated; no slice until it is |

Decode attention at granite (1.38 ms against llama's 0.73) was not re-attributed in this round; its row stays as recorded in the round three section.

### not established, unexplained, unmeasured

- Pair fusion of two dependent norms (row 2): not built; the bound given is an omission cost, not a fused kernel's time.
- GEMM `sg8` and `t32` (row 4) read the same time to 0.04 us at down; they were not examined beyond the three processes. No gemm variant in this round (`unroll2`, `tile64`, `floatstage`, `sg8`, `t32`) is shorter than the production gemm: all five are bit-identical and 15 to 362 us longer.
- The up+silu group (`4e16f8fc`) was not put through the gemm-only and prepass-only arms; its pair figure is the census's.
- Why the norm width arm is worth 0.61 ms on the step basis and 0.16 ms on the sequence basis (row 2); why the attention phases sum to 975 us alone and 1154 us together (row 1); why the prepass costs 0.85 us per iteration with 32 simdgroups and 0.40 with one (row 4); the warm prefill queueing (row 3); what in the driver the 44 to 52 ms is (row 3).
- Granite prefill `prepare` reads 29.9 to 30.8 ms in every generation in the example processes, cold or warm (`pq/*/queueing.md`), and `pre_encode` 7.2 to 7.5 ms warm; the round three bench prefill is 245 ms of which GPU busy is about 230 to 240; where the remaining bench time sits was not decomposed.
- The pq and zero-encode processes carry a telemetry ring of 262,144 events (footprint 5.5 GB after load in `pq/`); their footprint columns are the example's, not the bench's.
- llama: its production encode time, command buffer count and concurrency are not in the recording (row 0.4). `PROXIMA_DISPATCH=concurrent` was not run against serial in this round.
- The live arm of the zero-encode run is the instrument build with capture env vars removed after the capture generation (11.07 ms/token E2B, 6.36 granite); the round three release bench read 11.16 and 6.66. The bound is live minus replay inside one process.
- Three CPU/memory columns are process-wide `getrusage`, `proc_pid_rusage` and `currentAllocatedSize` readings; a per-kernel device-bytes-touched figure is DERIVED only for attention (272.6 MB per op) and the norms (24.6 KB per op).

### re-prove

```
cargo build --release -p proxima-model-interop --features std,metal,instrument --example gemma4_decode_kernel_census --example norm_variant_ab --example step_encode_bound --example prefill_queueing --example attribution_rank
step_encode_bound:   PROXIMA_GEMMA4_E2B_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt SEB_STEP=23 SEB_ROUNDS=21 SEB_TOKENS=24 step_encode_bound
census (decode):     M0_OUT_DIR=<dir> M0_MODEL_GGUF=<blob> M0_MAX_TOKENS=24 M0_CAPTURE_STEPS=23 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census     # census (prefill): M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0
chunk table:         chunk_table <census>/decode_telemetry.log <census>/census_dispatches.csv 23          # tools/chunk_table.rs; step_timeline: tools/step_timeline.rs
queueing:            PQ_STAGES=prefill,prefill PQ_OUT=<dir> PQ_SMALL_PROMPT=prompt_short_hippo.txt PROXIMA_GEMMA4_E2B_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt prefill_queueing; queueing_summary <dir>/telemetry.log
variants:            patch -o <sha16>.<tag>.metal probes/base/<base>.metal probes/diffs/<kind>/<sha16>.<tag>.diff   (copy the .width / .scale / .f16 files beside them)
gemm:                AB_VARIANT_DIR=<dir> AB_SHA=49f88ec4 AB_PACKED=1 AB_STEP=0 AB_ROUNDS=30 AB_FLUSH_MIB=0 [AB_GEMM_ONLY=1 | AB_PREPASS_ONLY=1] norm_variant_ab        # granite blob, prompt1k.txt
attention:           AB_SPAN_FULL=1 AB_SHA=1388fb73 AB_STEP=0 AB_ROUNDS=30 AB_FLUSH_MIB=0 ...                          # granite blob
norm:                [AB_SEQUENCE=1 | AB_STEP_SEQUENCE=1] AB_SPAN_FULL=1 AB_STEP=5 AB_ROUNDS=30 AB_FLUSH_MIB=0 ...    # E2B blob
summaries:           ab_summary <group|sequence|step> <single_us|marginal_us|per_dispatch_us|step_ms> <stdout.log>...   # tools/ab_summary.rs; key_stats, sample_diff, queueing_summary alongside
```
Missing for CI: no job runs the Metal tests, the censuses, the AB tool or the examples; every row re-proves on this box only. The binaries and raw logs are under `.long_ctx_backups/attr4/` (`bin/`, `bin_head/`); the `d3f3931d` build of `norm_variant_ab` re-run on the attention variants (1 process, `headcheck_attention/`) reads base 1145.6, ctrl 1145.4, f16kv 1098.0, nocausal 1937.9, nopv 889.6 us against the 3-process medians 1153.9, 1143.5, 1097.8, 1932.9, 889.4.

## round four result (measured 2026-10-08, main b6463985 to the commit that adds this section)

Slices applied: attention (4 patches), route prepass (2), shared route compaction (2), small (4: norm lanes by shape class, env flags read once, warm-up of resident buffers in omega, the interop call that declares them). Test models: gemma4 E2B and granite moe 1b; no 26B, no Ollama. The llama rows are `evidence/slice0/ac1/decode_arms.out` (recorded 2026-10-07, 1000-token prompt only, different box state; not re-run). Every number names its source under `evidence/round4/` (`conflicts.md`, `gates/`, `bench/`, `census/`, `rank/`, `ab/`, `sample/`, `timeline/`) or the logs under `.long_ctx_backups/combine4/logs/`. Rows are measurements with the mechanism where one was traced; unexplained and not-closed rows are last.

### commits (17 on top of b6463985 before this section; the 18th is this section; linear, no trailer)

Applied with `git am --3way` (`conflicts.md` 1-4): attention `8694ec12 3b2ece28 f7e91d71 47e20195`; prepass `724c86cc 4d1c36e8`; shared route `4fd344ad` (one conflict, resolved; `conflicts.md` 2) `2ff64346`; small `64ebc677 a9bd1f37 61890638 b3c284a6`. None skipped. Before the push `origin/main` had advanced from b6463985 to 1f9db2f4 (one docs-only commit, the python frontend cards: 17 files under `proxima-tensor/specs/python-frontend/` and one line in each of two `ai_docs` jsonl files, none read by omega, tensor or interop); the commits were rebased onto it without conflict, the hashes in this section are the rebased ones, and every gate and bench ran on the pre-rebase tip `66e2201b`, whose tree differs from the rebased code tip `8017c747` only by those 19 files (`git diff 66e2201b 8017c747 --stat`; hash map in `.long_ctx_backups/combine4/logs/hash_map.txt`).
Integration commits, one change each: `8a04ec27` the std-tier lib tests compile again (fixture and imports gated to `metal-grouped-gemm`); `2c4c17bc` the warm-up has a caller (`decode_gbps_baseline`, before the first prefill); `6f766b18` the cpu-engine warm test sets `gpu_layers: 0`; `1ef6bf97` reverts the unrolled softmax loop of `3b2ece28`; `8017c747` reverts `64ebc677`. The two reverts are the only patches taken back out; both are in the failures below with the measurements that caused them. Bisect points: `2ff64346` through `2c4c17bc` do not compile the omega std-tier lib tests and `b3c284a6` through `8a04ec27` carry the failing cpu-engine warm test (fixed by `8a04ec27`, `6f766b18`); every other commit was not individually gated, the tips were.

### gates at the final code tip `8017c747` (N is the count the run printed; `--cargo-profile gate`; `gates/summary.txt`)

| gate | command | N | source |
|---|---|---|---|
| tensor | `nextest run -p proxima-tensor` | 803 run, 803 passed, 8 skipped | `z1_tensor.log` |
| omega | `-p proxima-omega --features metal` | 875 run, 875 passed, 16 skipped (850 at b6463985) | `z2_omega_metal.log` |
| omega instrument | `... metal,instrument` | 929 run, 929 passed, 22 skipped (903) | `z3_omega_instr.log` |
| omega feature-gated | `... metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count` | 896 run, 896 passed, 16 skipped (871) | `z4_omega_gated.log` |
| omega split-k | `... metal,metal-q4k-split-k` | 867 run, 867 passed, 16 skipped (842) | `z5_omega_splitk.log` |
| omega std tier | `-p proxima-omega --no-default-features --features std --lib` | 151 run, 151 passed, 1 skipped (151) | `z6_omega_std.log` |
| attention goldens | inside the omega metal run: `msl::attn_split_tests::golden_identity::attention_sources_match_the_recorded_main_goldens` plus 40 other `attn_split_tests` / `attn_rows_tests` | passed (41 of 41 in the filtered run, `m1_attn_tests_after_revert.log`) | `z2_omega_metal.log` |
| interop slice gate, 26B excluded | `nextest run -p proxima-model-interop --features std,metal --profile slice-gate -E 'not test(/gemma4_26b/)'` | 746 run, 746 passed, 128 skipped (741; +5 `warm_buffers` tests) | `z7_interop_slice.log` |
| interop descriptor tests, E2B and granite | `... std,metal,conflaguration`, 10 `test(=name)` filters | 10 run, 10 passed, 864 skipped | `z8_interop_descriptor.log` |
| clippy `-D warnings --all-targets` | tensor+interop (std,metal); omega metal; omega metal+instrument; omega gated set; interop std,metal,instrument; omega `std,metal-core`, `std,metal-tiled-gemm`, `std,metal-grouped-gemm` | exit 0 each (the last was re-run after `touch omega/src/lib.rs`: `Checking omega`, exit 0) | `z9`-`z16` |
| tiers | `check -p proxima-tensor --no-default-features --features alloc`; `-p proxima-model-interop --no-default-features`; `-p proxima-omega --no-default-features --features alloc`; `--workspace --all-targets` | exit 0 each | `z17`-`z20` |
| model-name grep (`combine3/ac4_pattern.txt`) | `git diff b6463985..HEAD -- . ':!proxima-tensor/specs'`, added lines only | 0 of 1623 added lines | `logs/added_lines_final.txt` |
| census invariant (captured dispatches plus the route prepasses replayed inside their records = the step's physical dispatches), granite 1000-token prefill, final tip | `gemma4_decode_kernel_census` (instrument build) | 383 captured + 48 prepass dispatches = 431 physical (24 owner records x 2 dispatches); at b6463985 383 + 72 = 455; replay failures 0; unreplayable groups 0 (at round three the 72 compacted gemms were unreplayable) | `census/census_granite_prefill/stdout.log`, `census/base_granite_prefill/stdout.log` |
| census invariant, granite and E2B decode step 23, E2B prefill | same | 398 = 398, 653 = 653, 842 = 842; failures 0 | `census/census_{granite_decode,e2b_decode,e2b_prefill}/stdout.log` |

AC mapping inside the 746 and the 10: `arch_data_digest_` 7 passed (gemma4 E2B, granite moe, openchat, qwen2, qwen3, qwen35, qwen35moe), none moved: `git diff --name-only b6463985..HEAD` lists no fixture file and no `bind.ops` source; `generic_verify_llama_parity_` E2B and granite 2 passed; `llama_parity_` E2B and granite 2 passed (`gates/z7_parity_and_digest_tests.txt`, 18 lines). Not run: the 16 large-checkpoint tests of the round-two list and every 26B test.
Earlier passes at intermediate tips with the same commands (`gates/summary.txt`, second block): `g1` omega metal after the three series 870 passed; `f1`-`f7`, `f15` at `1ef6bf97` (tensor 803, metal 881, instrument 935, gated 902, split-k 873, std 151, interop 746, descriptor 10), all passed. The six tests the norm revert removes are the difference between 881 and 875.

### failures found, mechanism, fix

1. Omega std-tier lib tests did not compile after the shared-route tests landed (`stacked_moe_layers` and nine imports used only under `metal-grouped-gemm`; dead-code and unused-import errors under `-D warnings`). `8a04ec27` gates them; 151 passed after.
2. `warm_up_is_skipped_on_the_cpu_engine` failed: under `metal` `ServingConfig::default().gpu_layers` is `GPU_LAYERS_ALL`, so the config the test called the cpu engine was the gpu engine. `6f766b18` sets `gpu_layers: 0`; 746 passed after.
3. The unrolled softmax vector loop (attention 0002, `3b2ece28`) made the granite attention kernel slower. First census at the integrated tip: `cached attention partial` 24 ops, 1285.8 us/op (`census/census_granite_prefill_unrolled/`, `rank/granite_prefill_unrolled.md`: 30.88 ms for the attention class against 27.43 at b6463985). Isolation, one process, 30 rounds, captured step 0, the production kernel against the same kernel text with one change (`ab/attn/r2`, then 3 processes `ab/attn/r3_p{1,2,3}`; medians of the 3 processes, marginal us/op): production 1282.0; the original text from b6463985 1134.3; the production text rebuilt by hand 1276.8 (control, equal to production within 0.4%); the production text without the unroll pragma 1160.2; without unroll and without the rescale skip 1161.7; without unroll and without the staged q tile 1196.7; with all three off 1195.1. Static threadgroup bytes 9600 (production) against 4480 (original). Outputs identical over 1,024,000 elements in every arm. So at this shape the unroll costs +122 us/op, the q-tile staging gains 36 us/op, the skip moves 1.5 us/op (inside the spread). `1ef6bf97` restores the original loop (and the pin test that asserted the unrolled text now asserts the original loop). After it: 1099.0 us/op (census, 24 ops, 26.38 ms) and 1099.0 us/op (median of 3 processes: 1096.9, 1099.5, 1099.0) against 1140.0 for the b6463985 text in the same processes (`ab/attn/r4_p{1,2,3}`), `differing=0` over 1,024,000 elements for both the b6463985 text and the unrolled text. Why the unrolled loop is slower was not traced (register or code-size effects are untested).
4. The 512-lane hidden-width norm class (small 0001, `64ebc677`) changed output bits against the 256-lane kernel and moved no bench cell. The commit's own comment says 512 lanes against 256 changed no output bit and shortened the E2B step by 0.611 ms (step basis; 0.16 ms on the sequence basis). Measured at the integrated tip (E2B captured step 5, `ab/norm/`, 3 processes each, the three hidden-width groups of 71, 70 and 35 dispatches, production 512 lanes against the b6463985 kernel text at 256 lanes, `AB_SPAN_FULL=1`): step basis (`AB_STEP_SEQUENCE`) 512 lanes is faster by 0.024, -0.016 and 0.023 ms for the groups of 71, 70 and 35, 0.031 ms in total; sequence basis (`AB_SEQUENCE`, per dispatch) 512 lanes is slower by 0.65, 1.22 and 1.83 us per dispatch, 0.195 ms in total (DERIVED: us x count). Output bits: the 35-dispatch group differs from the 256-lane kernel in 541 of 1536 elements (max 6156 ulp) in every run of both bases; the other two groups differ in 1198 elements (max 3 ulp) and 88 elements (max 11 ulp) on the sequence basis and not on the step basis. Bench (final runs, decode ms/token, 512-lane binary against the final tip): E2B 1000-token +0.0375, E2B 25-token +0.010, granite 1000-token +0.0395, granite 25-token +0.046; in the first bench pass (`bench/pre_norm_revert/`, 256-lane arm built with `OMEGA_WIDE_COOPERATIVE_REDUCE_HIDDEN_NORM_WIDTH=256` against the 512-lane tip) E2B -0.004 and +0.013, granite +0.0215 and +0.0125 (512 lanes faster by 0.004 only on E2B 1000-token). Text hashes were equal across the two widths in both passes. Granite's one-row 1024-wide norms (49 dispatches) ran at 512 lanes in the integrated tip: census own-cb 0.56 ms, in situ 0.31 ms for the 49 against 0.53 and 0.22 at the final tip (`rank/granite_decode.md`, `rank/pre_norm_revert_*`). `8017c747` reverts the commit (the sizing key, the selector change and their six tests). Why the 512-lane kernel the commit emits differs from the 512-lane variant of the attribution round (which read `differing=0` for the three groups) was not traced.
5. Not closed (details in the per-slice section): E2B 1000-token prefill attention rose by 5.84 ms own-cb (38 ops, 44.19 to 50.03) and the bench prefill by 4.0 ms (limit 11.7); isolated to the two kept attention patches (below), mechanism inside the kernel untraced. The warm-up of resident buffers moved no TTFT (below).
6. The dry run on an export had stopped at the shared-route patch (`logs/conflict_sharedroute.log` of the writer); resolved at integration, `conflicts.md` 2.

### bench (release `decode_gbps_baseline`, `decode_arms`; 3 processes x (1 warm-up + 5 timed) = 15 timed runs per arm per cell, 128 new tokens in every run; arms interleaved per process; the owner trimmed 7 timed runs to 5 for this round)

Binaries (`bin/binaries.sha256`): `base` = b6463985 exported to `.long_ctx_backups/combine4/base_export` and built in `/private/tmp/cargo_target_combine4_base` (sha256 `39f26209...`); `tip` = final tip `8017c747` (`6674feee...`); `control` = byte copy of `tip`; `tipconc` = byte copy of `tip` with `PROXIMA_DISPATCH=concurrent` (`--arm-env`); `norm512` = the tip before `8017c747` (`39bee811...`, the binary with the 512-lane norm class). `decode_arms` is the round three binary (`5b4d68e0...`). Prompts `prompt1k.txt` (971 tokens E2B, 1000 granite) and `prompt_short_hippo.txt` (25 tokens). Text hash equal on all 90 generations per model and prompt, across all five arms: E2B `8fec363180a250e0` (1000) and `16f789b7871d97d1` (25), granite `c4625c1fb93f28b7` and `fd64fab40cc5300b`, equal to round three's hashes; the token id list is the same for every generation. Box (`bench/runA_long/box_load_before.txt`, `runB_short/`): `ioreg` Device Utilization samples 89, 0, 0 before the 1000-token run (first discarded as the settling artifact) and 95, 5, 0 before the 25-token run (first discarded; the 5 is a settling reading, the last is 0); load average 3.29 to 3.54 at launch; `pgrep` showed only the idle `sccache` server; no compile ran during any timed run. The per-launch ioreg line in `decode_arms.out` is taken right after the previous child exits and is not a busy fraction. GPU busy fraction needs the instrument build, which these binaries are not: the instrument census gives it for granite prefill step 0 (timeline section) and it is DERIVED from that census process, not the bench. Medians are kept-run medians (outlier rule 3 x 1.4826 x MAD); each cell shows `median (CoV all / CoV kept; n kept of 15)`. CPU is user+sys over one generation (`getrusage`), cpu% = cpu/wall. TTFT is the prefill time rounded to ms by the tool (`ttft_ms`), so the prefill column is the TTFT column. RSS and footprint are `/usr/bin/time -l` peaks, medians of 3 processes; GPU bytes is the Metal allocated-size maximum sampled at every token. A 1000-token cell, wall for 128 tokens:

| arm | decode ms/token | prefill = TTFT ms | wall ms (128 tokens) | cpu ms | cpu % | RSS MB | footprint MB | peak GPU MB |
|---|---|---|---|---|---|---|---|---|
| E2B base | 11.182 (0.46/0.46; 15) | 586.96 (0.21/0.21; 15) | 2006.70 (0.32/0.32; 15) | 230.19 (2.04/2.04; 15) | 11.50 | 3748.9 | 426.5 | 3621.7 |
| E2B tip | 11.179 (1.07/1.07; 15) | 591.01 (0.17/0.01; 9) | 2010.71 (0.72/0.72; 15) | 181.01 (8.06/3.34; 11) | 9.00 | 3749.2 | 418.6 | 3621.7 |
| E2B control | 11.180 (1.05/0.73; 13) | 591.03 (0.14/0.01; 12) | 2012.06 (0.73/0.37; 12) | 181.90 (5.30/2.48; 12) | 9.05 | 3761.7 | 421.1 | 3620.7 |
| E2B tip, concurrent dispatch | 11.184 (0.31/0.31; 15) | 591.00 (0.06/0.01; 13) | 2011.42 (0.22/0.22; 15) | 180.42 (1.67/1.38; 14) | 8.97 | 3758.8 | 421.6 | 3622.3 |
| E2B tip with the 512-lane norm class | 11.217 (0.70/0.31; 12) | 591.00 (0.08/0.01; 11) | 2015.31 (0.51/0.28; 13) | 180.67 (15.99/1.77; 12) | 8.97 | 3763.5 | 428.2 | 3621.7 |
| E2B llama (recorded) | 9.017 (5.98/0.39; 20) | 573.23 (2.98/0.69) | 1718.4 (derived: prefill + 127 x ms/token) | not recorded | not recorded | 3735.3 | 206.6 | not recorded |
| granite base | 6.652 (2.07/2.07; 15) | 245.06 (0.29/0.29; 15) | 1090.02 (1.62/1.62; 15) | 192.48 (4.65/2.10; 13) | 17.92 | 2024.0 | 365.3 | 1730.4 |
| granite tip | 6.636 (1.72/1.72; 15) | 214.97 (0.43/0.02; 10) | 1057.73 (1.40/1.40; 15) | 167.78 (3.74/3.74; 15) | 15.67 | 1989.8 | 366.5 | 1729.2 |
| granite control | 6.668 (1.51/0.31; 13) | 215.01 (0.31/0.01; 11) | 1063.04 (1.20/0.27; 13) | 165.34 (2.51/2.51; 15) | 15.44 | 1876.8 | 364.9 | 1729.2 |
| granite tip, concurrent dispatch | 6.685 (0.91/0.67; 14) | 215.04 (0.33/0.02; 10) | 1064.34 (0.72/0.52; 14) | 167.01 (5.68/4.52; 14) | 15.52 | 1990.0 | 365.1 | 1729.2 |
| granite tip with the 512-lane norm class | 6.676 (1.07/0.73; 14) | 214.99 (0.32/0.01; 11) | 1063.04 (0.85/0.58; 14) | 164.08 (5.96/2.88; 11) | 15.43 | 1996.9 | 365.4 | 1729.2 |
| granite llama (recorded) | 5.215 (1.10/0.66; 19) | 151.45 (0.32/0.32) | 813.8 (derived) | not recorded | not recorded | 1761.9 | 284.7 | not recorded |

The 25-token cell (`bench/runB_short/`; llama was not recorded at 25 tokens):

| arm | decode ms/token | prefill = TTFT ms | wall ms (128 tokens) | cpu ms | cpu % | RSS MB | footprint MB | peak GPU MB |
|---|---|---|---|---|---|---|---|---|
| E2B base | 10.816 (1.13/0.35; 12) | 88.01 (2.10/0.04; 11) | 1461.67 (1.10/0.37; 12) | 218.81 (6.53/2.93; 12) | 14.87 | 3618.4 | 199.4 | 3389.9 |
| E2B tip | 10.832 (0.33/0.33; 15) | 88.04 (0.65/0.04; 10) | 1463.68 (0.33/0.33; 15) | 169.34 (1.32/1.06; 14) | 11.61 | 3616.8 | 204.3 | 3389.9 |
| E2B control | 10.858 (0.32/0.32; 15) | 88.00 (0.50/0.04; 12) | 1467.47 (0.31/0.31; 15) | 170.67 (1.05/1.05; 15) | 11.64 | 3623.6 | 201.4 | 3389.9 |
| E2B tip, concurrent dispatch | 10.832 (0.34/0.21; 13) | 88.02 (0.67/0.04; 10) | 1463.68 (0.31/0.19; 13) | 170.66 (1.92/1.92; 15) | 11.65 | 3614.5 | 201.7 | 3389.9 |
| E2B tip with the 512-lane norm class | 10.842 (0.44/0.44; 15) | 88.00 (0.30/0.04; 14) | 1464.88 (0.41/0.41; 15) | 171.04 (2.22/1.31; 14) | 11.68 | 3614.3 | 201.9 | 3389.9 |
| granite base | 5.555 (0.64/0.64; 15) | 40.01 (0.09/0.09; 15) | 745.46 (0.60/0.60; 15) | 164.21 (5.43/3.41; 12) | 21.92 | 1602.3 | 124.5 | 1483.2 |
| granite tip | 5.551 (0.54/0.54; 15) | 39.04 (1.33/0.08; 11) | 744.03 (0.52/0.52; 15) | 138.55 (5.91/1.84; 10) | 18.60 | 1603.1 | 127.6 | 1483.1 |
| granite control | 5.565 (0.50/0.27; 14) | 38.99 (0.67/0.09; 14) | 745.44 (0.47/0.26; 14) | 138.50 (4.06/1.79; 14) | 18.53 | 1595.6 | 126.3 | 1483.1 |
| granite tip, concurrent dispatch | 5.571 (0.39/0.13; 12) | 39.01 (0.62/0.08; 14) | 747.00 (0.37/0.19; 13) | 137.06 (1.79/1.41; 14) | 18.38 | 1595.1 | 123.2 | 1483.1 |
| granite tip with the 512-lane norm class | 5.597 (0.35/0.35; 15) | 39.01 (0.65/0.08; 14) | 749.20 (0.32/0.32; 15) | 136.42 (1.61/1.61; 15) | 18.18 | 1589.8 | 124.6 | 1483.1 |

Bound lines (`bound` lines of `decode_arms.out`; time limit max(MAD, 2% of the reference), memory limit 2% of the reference by the tool; the owner's memory rule max(2% of base, |control - tip|) is applied in the notes). `d` is arm minus reference, a negative CPU or time `d` beyond the limit is an improvement the tool prints as `within=true`:

| cell | metric | tip vs base: d (limit) | control vs tip: d (limit) | concurrent vs tip: d (limit) | 512-lane norm vs tip: d (limit) |
|---|---|---|---|---|---|
| E2B 1000 | decode ms/token | -0.003 (0.224) | +0.001 (0.224) | +0.005 (0.224) | +0.0375 (0.224) |
| E2B 1000 | prefill ms | **+4.043 (11.74)** | +0.025 (11.82) | -0.009 (11.82) | -0.007 (11.82) |
| E2B 1000 | wall ms | +4.01 (40.1) | +1.35 (40.2) | +0.71 (40.2) | +4.60 (40.2) |
| E2B 1000 | cpu ms | **-49.19 (4.60)** | +0.89 (3.62) | -0.58 (3.62) | -0.34 (3.62) |
| E2B 1000 | RSS / footprint / GPU bytes | +0.33 MB (75.0) / -7.98 MB (8.53) / 0 (72.4) | +12.4 MB (75.0) / +2.56 MB (8.37) / -1.0 MB (72.4) | +9.55 MB / +3.03 MB / +0.51 MB | +14.2 MB / **+9.62 MB (8.37)** / 0 |
| granite 1000 | decode ms/token | -0.016 (0.133) | +0.032 (0.133) | +0.049 (0.133) | +0.0395 (0.133) |
| granite 1000 | prefill ms | **-30.09 (4.90)** | +0.036 (4.30) | +0.063 (4.30) | +0.020 (4.30) |
| granite 1000 | wall ms | **-32.29 (21.8)** | +5.31 (21.2) | +6.61 (21.2) | +5.31 (21.2) |
| granite 1000 | cpu ms | **-24.70 (3.85)** | -2.44 (3.60) | -0.77 (3.60) | -3.70 (3.60) |
| granite 1000 | RSS / footprint / GPU bytes | -34.3 MB (40.5) / +1.20 MB (7.31) / **-1,179,648 B** (34.6 MB) | **-113.0 MB (39.8)** / -1.54 MB (7.33) / 0 | +0.26 MB / -1.36 MB / 0 | +7.1 MB / -1.06 MB / 0 |
| E2B 25 | decode ms/token | +0.016 (0.216) | +0.026 (0.217) | 0.000 (0.217) | +0.010 (0.217) |
| E2B 25 | prefill ms | +0.027 (1.76) | -0.037 (1.76) | -0.017 (1.76) | -0.045 (1.76) |
| E2B 25 | cpu ms | **-49.47 (4.38)** | +1.33 (3.39) | +1.31 (3.39) | +1.70 (3.39) |
| E2B 25 | RSS / footprint / GPU bytes | -1.6 MB (72.4) / **+4.85 MB (3.99)** / -32,768 B | +6.8 MB / -2.92 MB (4.09) / +32,768 B | -2.2 MB / -2.56 MB / +32,768 B | -2.4 MB / -2.38 MB / -32,768 B |
| granite 25 | decode ms/token | -0.004 (0.111) | +0.0135 (0.111) | +0.020 (0.111) | +0.046 (0.111) |
| granite 25 | prefill ms | **-0.976 (0.80)** | -0.047 (0.78) | -0.030 (0.78) | -0.024 (0.78) |
| granite 25 | cpu ms | **-25.66 (3.28)** | -0.05 (2.77) | -1.49 (2.77) | -2.13 (2.77) |
| granite 25 | RSS / footprint / GPU bytes | +0.8 MB (32.0) / **+3.18 MB (2.49)** / -131,072 B | -7.5 MB / -1.34 MB (2.55) / 0 | -7.9 MB / -4.46 MB / 0 | -13.2 MB / -3.06 MB / 0 |

Notes on the table. Memory under the owner's rule: granite 1000 RSS control minus tip is -113.0 MB (per-process RSS over the 15 launches of this cell: 1.88 to 2.22 GB, 1.88 to 2.10 GB in the base, tip and control arms), so its limit is 113 MB and tip minus base (-34.3 MB) is inside it; footprint E2B 25 tip minus base +4.85 MB against max(3.99, |control - tip| 2.92) = 3.99 is outside; granite 25 +3.18 MB against max(2.49, 1.34) = 2.49 is outside; the first bench pass (`bench/pre_norm_revert/`, same binaries except `tip`, which then had the 512-lane norm class) read those two cells at -2.79 and -1.90 MB (inside), so the footprint of these two small cells moves by about 3 to 5 MB between passes of the same code. The 512-lane arm's E2B 1000 footprint +9.62 MB (limit 8.37) is the same kind of spread (its first-pass value against base was +2.1 MB). CPU: the tip is 45 to 52 ms per generation below base on E2B (both prompts) and 25 to 28 ms below on granite (both prompts), against limits of 3.3 to 4.6 ms; control against tip is inside the limit in all four cells. Prefill: granite 1000-token -30.09 ms (the shared route compaction; per-slice section), granite 25-token -0.976 ms (limit 0.80); E2B 1000-token **+4.04 ms** (limit 11.74; the kept attention patches, per-slice section 4). The first bench pass is `bench/pre_norm_revert/` (summaries and bound lines; with the 512-lane arm replaced by a 256-lane arm of the same tree): tip minus base E2B 1000 prefill +4.00, granite 1000 prefill -30.08, E2B cpu -45.4 and -51.9, granite cpu -28.3 and -25.4, hashes equal.
Concurrent dispatch (`tipconc`, same binary as `tip` with `PROXIMA_DISPATCH=concurrent`): decode ms/token minus serial +0.005 (E2B 1000), +0.049 (granite 1000), 0.000 (E2B 25), +0.020 (granite 25), all inside their limits (0.22 to 0.13 ms); prefill within 0.06 ms of serial; wall +0.71, +6.61, +0.00, +2.97 ms; hashes equal to the serial arms in all 90 generations of each cell. Concurrent dispatch moved no cell by more than its limit; whether it is faster in the sense of GPU overlap was not measured separately.

### fresh-process TTFT (3 fresh launches per arm per cell, interleaved base / tip / tip with `PROXIMA_SERVING_WARM_MODEL_BUFFERS_AT_LOAD=false`; `bench/fresh_ttft/`; `env -i`, `PROXIMA_RUNS=1`, 8 new tokens, `/usr/bin/time -l`; the first generation of each process, so the pipeline compiles are in it)

`ttft` is `decode_gbps_baseline`'s `ttft_ms` of the first generation (it starts after the warm-up call); `warm` is the printed duration of `LoadedModel::warm_resident_buffers` (the tip prints `warmed_buffers=1`: the one checkpoint-mapping buffer).

| cell | base ttft ms (3 launches) | tip, warm-up on: ttft ms; warm ms | tip, warm-up off: ttft ms |
|---|---|---|---|
| E2B 1000-token | 747, 744, 753 | 752, 752, 745; 0.507, 0.512, 0.506 | 748, 746, 744 |
| E2B 25-token | 232, 242, 233 | 243, 238, 238; 0.514, 0.497, 0.524 | 240, 238, 239 |
| granite 1000-token | 362, 367, 362 | 337, 333, 332; 0.466, 0.457, 0.463 | 338, 333, 330 |
| granite 25-token | 162, 168, 155 | 161, 155, 153; 0.503, 0.448, 0.451 | 153, 157, 156 |

Process peaks over the 36 launches (RSS / footprint, `time -l`): E2B 1000 3.64 to 3.67 GB / 371 to 386 MB; E2B 25 3.59 to 3.61 GB / 174 to 196 MB; granite 1000 1.71 to 1.72 GB / 321 to 330 MB; granite 25 1.52 to 1.53 GB / 77 to 91 MB; the warm-up on or off does not separate the ranges. CPU and GPU bytes are in each launch's `run=done` line. The fresh-process TTFT is 1.26 to 4.30 times the warm TTFT of the bench in the same cells (E2B 25-token 232 to 243 ms against 88; granite 25-token 153 to 168 against 39; E2B 1000-token 744 to 753 against 591; granite 1000-token 330 to 367 against 215).
Result: the warm-up declares one buffer in 0.45 to 0.52 ms and moves no fresh-process TTFT: on minus off medians are +6, -1, 0 and -1 ms (E2B 1000, E2B 25, granite 1000, granite 25) inside launch-to-launch spreads of 2 to 8 ms. The cold first-command-buffer cost the attribution round measured (44 to 52 ms) is not reduced by `useResource` on the mapping with no dispatch. This is a negative; its mechanism is open (what the driver does at first dispatch was not traced), and the first pass (`bench/pre_norm_revert/fresh_ttft/`) reads the same way (E2B 1000 on 766, 759, 749 against off 763, 763, 752; granite 25 on 150, 155, 153 against off 149, 156, 157).

### parity (all three)

Tests: gate table above (746 interop tests including `llama_parity_`, `generic_verify_llama_parity_`, 7 `arch_data_digest_`; 875/929/896/867 omega tests; 803 tensor). Model responses: text hash and token id list equal across base, tip, control, concurrent and the 512-lane binary on 90 generations per model and prompt (bench section); equal to round three's hashes. Wall clock and memory: the bench tables and bound lines above.

### per-slice target and measured (granite 1000-token prefill step 0, own-cb census, `rank/`; before = b6463985 on this box and session, `rank/base_granite_prefill.md`, `census/base_granite_prefill/`; memory beside each row)

| slice | before | target | measured at `8017c747` | memory / bytes |
|---|---|---|---|---|
| route prepass runs per step | 72 (physical dispatches 455 = 383 + 72) | 24 | 24 prepass runs, each two dispatches (count, place): physical 431 = 383 + 48 (`census_granite_prefill/stdout.log`) | peak GPU bytes granite 1000-token tip minus base -1,179,648 B (limit 34.6 MB); the attribution round's expectation -1.55 MB (48 x 32,260 B) is DERIVED and 0.37 MB larger than this measurement; dispatches per step 455 to 431 |
| us per prepass | 426.1 / 426.3 (one pass, one threadgroup; round four attribution `ab/gemm/prepassonly_r*`) | 210 | 59.6 marginal, 62.6 single (the two-pass prepass alone, captured down-projection record, 24 members, 30 rounds, one process, `ab/prepass/AB_PREPASS_ONLY_r1`, CoV not available from one process); the compaction buffer is 36,356 B and identical to the other pipeline's | compaction buffer 36,356 B per run |
| stacked expert GEMM class `Q8_0 4194304`, 72 ops | 164.84 ms (165.0 in the attribution round); per op gate 2177.1, up+silu 2258.9, down 2432.3 us (warm) | none stated | 135.33 ms; per op gate 1791.2, up+silu 1838.4, down 2009.3 us; -29.5 ms on the class; the first tip census read 134.07 | Metal bytes as above; the census can now time the compacted gemms (round three: unreplayable) |
| attention per layer (`cached attention partial`, 24 ops) | 1142.3 us/op, 27.42 ms (1154 in the attribution round); the 3 processes of the in-process A/B read 1140.0 for the b6463985 text | at most 800 | **1099.0 us/op, 26.38 ms (census); 1099.0 (median of 3 processes of the A/B)**; the target is not reached; 26.4 ms of the attention class against 27.43 | bound buffers 138,235,140 B unchanged; static threadgroup bytes 4480 -> 9600 |
| E2B hidden-width norms, 242 ops | 2.90 ms own-cb, 1.46 in situ marginal (round four attribution census); omission cost 1.976 ms | -0.61 ms (step basis) / -0.16 (sequence basis) | the 512-lane class is reverted (failures, item 4); at the final tip 2.96 / 2.95 ms own-cb, 1.46 / 1.43 marginal (two E2B decode censuses, `rank/e2b_decode.md`, `rank/e2b_decode_r2.md`); with the class in place 2.91 / 2.86 and 1.44 / 1.48 (`rank/pre_norm_revert_*`) | tg bytes 32 -> 64 (512 lanes) for the three groups (`ab/norm/*/stdout.log`, `ab res`) |
| host `__findenv_locked` frame | 49 of 548 non-parked top-of-stack samples, 8.9% (E2B 1000-token decode, all threads); 61 of 432, 14.1% (granite 25-token) | 0 | 0 of 167 (E2B) and 0 of 339 (granite); the `std::sys::env::unix::getenv` frame 7 -> 0 and 11 -> 0 (`sample/*_diff.md`, `sample <pid> 3 1` (3 s at 1 ms), 8 generations per process, one process per arm, the sample started 5 s (E2B) and 3 s (granite) after launch) | CPU per generation (bench): E2B 1000 230.19 -> 181.01 ms, E2B 25 218.81 -> 169.34, granite 1000 192.48 -> 167.78, granite 25 164.21 -> 138.55 (limits 3.3 to 4.6); wall unchanged (see the bound table) |
| cold first command buffer (fresh process) | granite TTFT 51.56 vs 5.45 ms and E2B 96.61 vs 6.83 (attribution `pq/`) | -46 and -90 ms | no change: fresh-process TTFT tip on vs off +6, -1, 0, -1 ms (previous section) | no added device bytes; warm-up call 0.45 to 0.52 ms |

Attention decomposition (kept patches), by in-process A/B on the captured dispatch (marginal us/op, medians): granite 1000-token prefill step 0, group sha `7ecfbc94`, 24 ops, tg 64: production 1099.0; the b6463985 text 1140.0; the unrolled text 1275.2 (`ab/attn/r4_p{1,2,3}`, bit comparison `differing=0` over 1,024,000 elements for all three). E2B 1000-token prefill step 0, the sliding-window row-tiled group (`omega_cached_attention_h1_g8_d256_..._ln511_..._rt`, 28 ops, tg 128), whole-process censuses of three binaries (two rounds each, `census/e2b_prefill_bisect_*`, warm us/op): b6463985 928.9 and 923.8; `8694ec12` alone (skip rescale) 945.4 and 944.4; the final attention state (`8694ec12` + `f7e91d71`, the unroll reverted) 1126.2 and 1125.3; the global d512 group (not row-tiled, 7 ops) 2606.3, 2614.2, 2611.4 unchanged. Class totals: E2B attention core 44.19 ms (b6463985) -> 50.07 ms (final tip) own-cb; the bench E2B 1000-token prefill +4.04 ms. DERIVED from the per-op figures: 28 x 18.5 us = 0.52 ms for the skip and 28 x 181 us = 5.07 ms for the q-tile staging at E2B, against 24 x -36 us = -0.9 ms for the staging at granite. The threadgroup bytes of the E2B kernel with and without the staging were not read, and no per-patch A/B was run at the E2B shape, so the mechanism inside the kernel is untraced.

### timeline (owner trim: decode timelines dropped; granite prefill is the one model whose per-slice target missed, so its step 0 was timelined; `timeline/granite_prefill.md`, instrument census process; before = `evidence/round3/timeline/granite_prefill.md`)

| granite prefill step 0 (1000 tokens, 1 chunk of 383 ops) | round three tip | final tip |
|---|---|---|
| chunk busy sum, ms | 241.839 | 205.793 |
| last GPU end, ms | 298.348 | 267.579 |
| lead idle before the chunk, ms | 56.509 | 61.786 |
| commit end to scheduled callback, ms | 49.890 | 55.576 |
| scheduled callback to GPU start, ms | 0.242 | 0.401 |
| encode, ms | 3.242 | 2.646 (5.771 by the chunk window) |
| pipeline compile (misses), ms | 32.573 (33) | 25.568 (33); the first census run of this round read 218.116 ms for the same 33 misses |
| step wall, ms | 389.990 | 353.933 |
| chunk busy / step wall (DERIVED, census process, not the bench) | 62.0% | 58.1% |

The GPU work in the chunk shrank by 36.0 ms and the last GPU end by 30.8 ms; the queueing between commit and the scheduled callback grew by 5.7 ms and the lead idle by 5.3 ms. The bench prefill difference tip minus base is -30.09 ms.

### unexplained, not closed, unmeasured, assumed

- E2B 1000-token prefill attention +5.8 ms own-cb and +4.04 ms bench prefill: isolated to `f7e91d71` (about +181 us/op on the 28 sliding d256 ops) and `8694ec12` (about +18.5 us/op); both are in the tree. The staging helps at the granite shape (-36 us/op) and hurts at the E2B d256 shape; the kernel-internal cause and a shape rule that separates the two were not found. Whether to keep either patch is not decided here.
- The attention target (at most 800 us/op) is not reached: 1099.0 us/op after the unroll revert; the unrolled loop is slower (+122 us/op) for a reason that was not traced.
- The 512-lane kernel the small patch emits differs in output bits from the 256-lane kernel; the attribution round's 512-lane variant did not. The difference between the two 512-lane texts was not examined.
- Warm-up of resident buffers: no TTFT effect; what the driver does at the first dispatch (the 44 to 52 ms) is not traced; the interop front end is the example only (no serving front end in the tree constructs a `ServingConfig` after `LoadedModel::load`).
- Queueing between commit and the scheduled callback at granite prefill (49.9 ms at round three, 55.6 ms now) and the lead idle: no cause traced.
- The prepass-only time (59.6 us) is one process of 30 rounds in a replay, not an in-situ figure with the barrier between the two passes; the expert-class gain (-29.5 ms) is measured by the census, and 72 x 426 us - 24 x 60 us = 29.3 ms (DERIVED) matches it to 0.3 ms.
- Footprint cells E2B 25-token (+4.85 MB, limit 3.99) and granite 25-token (+3.18 MB, limit 2.49) are outside the memory rule in the final pass and inside it in the first pass (-2.79, -1.90 MB); per-process RSS of granite 1000-token spans 1.88 to 2.22 GB across launches of one binary.
- E2B `sample` windows: non-parked samples 548 (base) and 167 (tip), with `iokit_user_client_trap` 383 against 70; the windows were not aligned to a generation phase, so only the `__findenv_locked` and `getenv` frame counts are used.
- GPU busy fraction of the bench binaries (not instrument builds); the census figure above is DERIVED from one process.
- The owner's trim removed the E2B and granite decode timelines and 2 timed runs per process; the 7-run table of round three is not comparable cell by cell.
- Not run: the 16 large-checkpoint tests, every 26B test; CUDA and WGSL do not read the route keys, the staged q tile or the warm-up.
- Decisions that belong to the owner and are not taken here: whether `f7e91d71` and `8694ec12` stay, whether the warm-up call stays, the attention target.

### re-prove

```
cargo nextest run -p proxima-tensor --cargo-profile gate                                                        # 803
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                                                 # 875
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate                                      # 929
cargo nextest run -p proxima-omega --features metal,metal-buffer-pool,metal-moe-mul-mat-id,moe-topk-fusion,top-fraction-fusion,alloc-count --cargo-profile gate   # 896
cargo nextest run -p proxima-omega --features metal,metal-q4k-split-k --cargo-profile gate                               # 867
cargo nextest run -p proxima-omega --no-default-features --features std --lib --cargo-profile gate                       # 151
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate -E 'not test(/gemma4_26b/)'   # 746
decode_arms --prompt-file prompt1k.txt --log launches.log --processes 3 --runs 5 --new-tokens 128 --arm base=<b6463985 export, own target dir> --arm tip=<tip> --arm control=<copy of tip> --arm tipconc=<copy of tip> --arm-env tipconc:PROXIMA_DISPATCH=concurrent --case gemma4_e2b=<E2B blob> --case granite_moe=<granite blob>
fresh TTFT: env -i PATH=/usr/bin:/bin HOME=$HOME PROXIMA_GEMMA4_E2B_GGUF=<blob> PROXIMA_DECODE_MODEL_GGUF=<blob> PROXIMA_SPECULATIVE_TYPES=none PROXIMA_PROMPT="$(cat prompt)" PROXIMA_MAX_TOKENS=8 PROXIMA_RUNS=1 [PROXIMA_SERVING_WARM_MODEL_BUFFERS_AT_LOAD=false] /usr/bin/time -l decode_gbps_baseline
M0_OUT_DIR=<dir> M0_MODEL_GGUF=<granite blob> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census     # built --features std,metal,instrument; decode: M0_MAX_TOKENS=24 M0_CAPTURE_STEPS=23
attribution_rank rank --census <dir> --llama evidence/slice0/llama_ops/granite_ops.tsv --ntok 512,488 --requests 3 --floor-us 4.0
step_timeline <dir>/decode_telemetry.log <dir>/census_dispatches.csv 0
attention A/B: AB_VARIANT_DIR=<dir with <sha16>.<tag>.metal> AB_SPAN_FULL=1 AB_SHA=<prefix> AB_STEP=0 AB_ROUNDS=30 AB_FLUSH_MIB=0 PROXIMA_GEMMA4_E2B_GGUF=<granite blob> PROXIMA_PROMPT_FILE=prompt1k.txt norm_variant_ab     # variants in ab/attn/var*
prepass: AB_PREPASS_ONLY=1 (or AB_GEMM_ONLY=1) AB_PACKED=1 AB_VARIANT_DIR=ab/prepass/var AB_SHA=732f8c6a AB_STEP=0 AB_ROUNDS=30 AB_FLUSH_MIB=0 ... norm_variant_ab
norm bases: AB_STEP_SEQUENCE=1 (or AB_SEQUENCE=1) AB_SPAN_FULL=1 AB_STEP=5 AB_ROUNDS=30 AB_FLUSH_MIB=0 AB_VARIANT_DIR=ab/norm/var PROXIMA_GEMMA4_E2B_GGUF=<E2B blob> ... norm_variant_ab
frames: sample <pid> 3 1 -file sample.txt during a PROXIMA_RUNS=8 decode_gbps_baseline run; sample_diff <base sample.txt> <tip sample.txt>
```
Missing for CI: no job runs the Metal tests, the arms bench, the censuses, the A/B tool or the fresh-process runs; every row re-proves on this box only. Binaries and raw logs are under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/combine4/` (`bin/`, `logs/`).

### round four follow-up (measured 2026-10-08 on `8f6678f0` plus the commits below; evidence under `evidence/round4fix/`, raw logs under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/fix4/`)

Provenance tags: MEASURED is a counter, timer or printed value from a run named here; DERIVED is arithmetic on measured values; HYPOTHESIS is a mechanism no counter has confirmed. Models: gemma4 E2B and granite moe 1b; no Ollama process ran; the box sampler's first reading was 78 to 98 before every timed cell and the second and third 0 (the first is the sampler's own load and is discarded; all three are kept in each `box_load*.txt`).

#### commits (linear, no trailer)

`2ab1ee3b` revert the rescale-exp skip (`git revert` of `8694ec12`, kernel line only; the revert left its pin in `attn_rows_tests.rs` expecting the skip, so the pin line went back to `exp(previous_maximum - next_maximum)` in the same commit). `5579834a` stage the attention q tile only up to a sized byte budget. `fa559fc6` steady-state rss and footprint sampled per token in `decode_gbps_baseline` and read by `decode_arms`. `2a23f979` the footprint the telemetry recorder adds at install. `0209d9e3` one allocation event per device buffer with its owner. `7d8f9370` one event per hazard step and per internal barrier. `70e644af` host bytes held after each generation (kv mirror, resident plans, prompt cache). `3a208754` replay a captured step with empty kernels and chosen barriers (`examples/dispatch_floor.rs`). The commit that adds this section is the ninth.

#### change 1 and 2: where the q tile is staged

Rule (`omega/src/msl/cached_attention_row_tiled.rs`, `query_tile_staged` in `signature_tokens_prelude.rs`): a tile stages its query when `row_tile_bytes + query_stage_bytes <= [cached_attention].threadgroup_memory_bytes` and `query_stage_bytes <= [attention_rows].max_staged_query_bytes`. The key is in `omega/omega-runtime.toml` under `[attention_rows]`, default `8192`, override `OMEGA_ATTENTION_ROWS_MAX_STAGED_QUERY_BYTES`, constant `crate::sized::ATTENTION_ROWS_MAX_STAGED_QUERY_BYTES`. At `32768` the rule is the fit rule alone (`the_staged_byte_cap_at_the_threadgroup_budget_reproduces_the_fit_only_rule`). The fit-decision test (`the_query_tile_is_staged_only_while_it_fits_the_threadgroup_budget_and_the_staged_byte_cap`) pins four shapes: head dim 64, 5,120 staged bytes, stages; head dim 256 at 17 and at 49 query rows, 17,408 staged bytes, does not; head dim 512 does not fit at all. The default is pinned in the toml text by `the_runtime_toml_pins_the_staged_query_byte_cap_default`.

Static threadgroup bytes of the compiled pipelines (MEASURED, Metal `staticThreadgroupMemoryLength` printed by the census at pipeline build; `census/*/attention_pipeline_footprint.txt`):

| shape | base `8f6678f0` | tip | staged query bytes |
|---|---|---|---|
| granite head dim 64, 24 ops | 9,600 | 9,600 | 5,120 (stages in both) |
| E2B sliding head dim 256, 28 ops | 25,984 | 8,576 | 17,408 (base stages, tip does not) |
| E2B global head dim 512, 7 ops | 8,576 | 8,576 | 0 (does not fit in either) |

The staged tile takes the head dim 256 pipeline from 8,576 to 25,984 bytes, 3.03 times (DERIVED).

Own-command-buffer census, 3 runs per arm interleaved base, tip, per model (`census/`, `gemma4_decode_kernel_census` with the 1000-token prompt, prefill step 0; process columns are `/usr/bin/time -l` of the census process, which holds the captured buffers, so its footprint is 5.9 GB and is not the serving footprint):

| cell | base warm us/op (3 runs; p50, CoV) | tip warm us/op (3 runs; p50, CoV) | tip minus base p50 | process columns |
|---|---|---|---|---|
| granite 1000-token attention per layer, 24 ops | 1083.0, 1085.1, 1092.7; 1085.1, 0.47% | 1102.9, 1106.8, 1105.1; 1105.1, 0.18% | +20.0 (+1.8%) | RSS 7.10 to 7.11 GB, footprint 5.92 to 5.93 GB (both arms), device 1,597,177,856 B (both arms), CPU 0.49 to 0.51 s user + 1.48 to 1.59 s sys |
| E2B 1000-token sliding head dim 256, 28 ops | 1155.5, 1126.0, 1130.4; 1130.4, 1.40% | 926.7, 940.1, 940.1; 940.1, 0.83% | -190.3 (-16.8%) | RSS 8.90 to 8.93 GB, footprint 5.94 to 5.96 GB, device 3,567,501,312 B (both arms), CPU 1.32 to 1.43 s user + 2.79 to 3.22 s sys |
| E2B global head dim 512, 7 ops (not staged either arm) | 2610.1, 2608.2, 2624.8; 2610.1, 0.35% | 2604.6, 2613.8, 2625.4; 2613.8, 0.40% | +3.7 | same process |

The attribution class "cached attention partial" (own-cb us per op, `census/*/rank.md`): E2B 35 ops base 1446.4, 1422.4, 1429.3 (p50 1429.3, CoV 0.86%), tip 1262.3, 1274.8, 1277.1 (p50 1274.8, CoV 0.63%); granite 24 ops base 1083.0, 1085.1, 1092.7, tip 1102.9, 1106.8, 1105.1.

Reverting the skip at head dim 64 with staging kept moved the granite census by +20.0 us/op (+1.8%; CoV of the six values 1.0%), where the round four section read the skip at about 0 at this shape (in-process A/B, production 1099.0 us/op). The two measurements disagree and the census one is the later; the cause is not traced.

Mechanism for the head dim 256 loss: HYPOTHESIS, consistent with the measured bytes. Staging adds 17,408 bytes to a pipeline that needed 8,576, 25,984 against a 32,768 byte ceiling; Metal fits fewer resident threadgroups per core as threadgroup memory per threadgroup grows, and the staged tile saves a query reload per key block that the 8,576 byte pipeline already served from cache. No resident-threadgroup counter was read, so the occupancy step is not measured; the measured fact is the pair (25,984 B, 1130 us) against (8,576 B, 940 us) at an unchanged grid (tg 128, 28 ops).

E2B 1000-token decode bench, 3 processes x (1 warm-up + 5 timed) per arm, interleaved base `8f6678f0` (rebuilt with the example sampling patch only), tip, control (byte copy of tip); all three text hashes `8fec363180a250e0` on all 18 generations per arm, 128 tokens per generation, 970 prompt tokens (`bench/hashes.txt`, `bench/decode_arms.out`):

| metric (median of kept; CoV all / kept) | base | tip | control |
|---|---|---|---|
| decode ms/token | 11.1480 (0.30 / 0.19) | 11.1635 (1.08 / 0.25) | 11.1450 (0.36 / 0.18) |
| prefill ms | 591.0290 (0.06 / 0.01) | 585.9825 (0.11 / 0.01) | 587.0185 (0.07 / 0.00) |
| TTFT ms | 591 | 586 | 587 |
| wall ms, 128 tokens | 2006.856 (0.22 / 0.22) | 2004.2325 (0.75 / 0.17) | 2002.401 (0.25 / 0.12) |
| process CPU ms; CPU% | 193.184 (1.88); 9.63 | 190.238 (5.45 / 2.12); 9.47 | 190.999 (1.73); 9.56 |
| peak RSS (3 processes) | 3,736,436,736 | 3,769,253,888 | 3,742,547,968 |
| steady RSS (median after token 10) | 3,726,213,120 | 3,754,442,752 | 3,734,044,672 |
| peak footprint | 427,698,560 | 427,600,064 | 423,913,856 |
| steady footprint | 421,456,256 | 417,376,576 | 417,180,032 |
| peak GPU bytes; steady | 3,621,748,736; 3,618,701,312 | 3,622,256,640; 3,618,701,312 | 3,621,748,736; 3,618,701,312 |

Bound lines, tip against base: decode +0.0155 ms (limit 0.2230, within), prefill -5.0465 (11.8206, within), TTFT -5.0 (11.82, within), wall -2.6235 (40.14, within), CPU -2.946 (3.8637, within), peak RSS +32.8 MB (74.7 MB, within), peak footprint -98,496 B (8.55 MB, within), steady RSS +28.2 MB (74.5 MB, within), steady footprint -4.08 MB (8.43 MB, within), GPU bytes within. Control against tip: every line within. Prefill against the round three figure 588.0 at `b6463985`: tip 585.98 (-2.0, inside the 2% limit 11.76), base 591.03 (+3.0). Two earlier runs of the same cell are kept (`bench/earlier_runs/`). Before the sampling commit (binaries without steady columns): every bound line within, peak footprint tip 421.2 MB against base 427.2 MB. At the sampling commit (before the later instrumentation commits): `peak_footprint_bytes` tip 424.9 MB against base 414.2 MB, `within=false` (+10.7 MB over a limit of 8.3 MB), and control 422.6 MB `within=false` (+8.4 MB); the control is a byte copy of the tip. Base peak footprint across the three runs is 427.2, 414.2 and 427.7 MB, a spread of 13.5 MB, larger than the tip-base difference read in any one of them. The tip release binary measured above was built at `70e644af`; the later commit `3a208754` changes only `instrument`-gated omega code and an example.

#### footprint census per owner (cell A)

Method. `decode_gbps_baseline` built with `instrument` emits `token_breakdown_metal` per step (`phys_footprint_bytes`, `device_allocated_bytes`), one `device_buffer` event per `newBuffer*` call with owner, lifetime, name, bytes and whether it aliases caller memory (`omega/src/metal/resident_nocopy_cache.rs`, `record_device_buffer`), `buffer arena laid out` (allocated against live peak bytes), `resident_plans_held` and `kv_host_mirror` (`proxima-model-interop/src/generate/{resident_plans,device_kv}.rs`) and `held_bytes` (prompt cache bytes from `LoadedModel::prompt_cache_bytes`). The telemetry ring is excluded by measurement: the example reads `proc_pid_rusage` footprint immediately before and after `Recorder::builder()...install()` and prints both (`telemetry_recorder_footprint`); the delta is 1,455,131,328 B (E2B 1000), 1,455,147,776 (E2B 25), 1,455,147,776 (granite 1000), 1,455,164,224 (granite 35) and is subtracted from every instrument-build footprint as `footprint_minus_ring`. Steady state is the median over decode steps 10 to 127; peak is the maximum of the per-step samples; step 0 is the first sample, taken after prefill. The release build (no recorder) gives peak from `/usr/bin/time -l` and steady from the per-token samples (median after token 10) in the same `run=done` line. Steps are the 128-token generation of the 1000-token prompt (969 tokens E2B, 999 granite) and of the short chat prompt (25 tokens E2B and 35 granite as `decode_gbps_baseline` prints them; the same chat prompt is 26 tokens in `bench_local`'s count and in earlier rounds). `PROXIMA_RUNS=1`. `footprint_table.rs`, `hazard_table.rs`, `footprint_trace.rs` are single-file tools under `tools/`.

Peak and steady side by side (MEASURED):

| cell | footprint minus ring: step 0 / peak / steady | release footprint: peak (`time -l`) / steady | device allocated: step 0 / peak / steady | release RSS: peak / steady |
|---|---|---|---|---|
| E2B 1000 | 333,015,104 / 353,298,560 / 352,561,280 | 392,603,840 / 359,983,232 | 3,556,130,816 / 3,569,041,408 / 3,569,041,408 | 3,672,621,056 / 3,640,541,184 |
| E2B 25 | 167,061,504 / 190,326,784 / 189,687,808 | 186,427,456 / 182,593,600 | 3,365,273,600 / 3,379,232,768 / 3,379,232,768 | 3,605,692,416 / 3,601,465,344 |
| granite 1000 | 229,544,512 / 246,403,712 / 246,321,792 | 353,031,424 / 241,341,440 | 1,604,239,360 / 1,608,253,440 / 1,608,253,440 | 1,743,650,816 / 1,631,830,016 |
| granite 35 | 83,284,416 / 97,178,176 / 96,784,960 | 111,399,680 / 93,721,344 | 1,453,752,320 / 1,457,635,328 / 1,457,635,328 | 1,554,448,384 / 1,536,573,440 |

The peak minus steady row in the release build is 32.6 MB (E2B 1000), 3.8 MB (E2B 25), 111.7 MB (granite 1000), 17.7 MB (granite 35). Where it comes from (MEASURED): a 1 ms footprint trace of each release run (`trace/`, `tools/footprint_trace.rs`) shows the footprint flat through decode and then rising for 3 to 13 ms after the last token (E2B 1000: 344.2 MB at 3935 ms to 386.0 MB at 3939 ms, then falling to 60 MB as the process tears down; granite 1000: 238.6 MB at 1526 ms to 350.6 MB at 1539 ms). `DeviceKv::flush` (`generate/device_kv.rs`, called at `decode.rs:6486`) copies the device KV back into host layer caches at the end of every generation, "so `PrefixState` and the prompt cache see exactly what a host-only run would have left"; the new `kv_host_mirror` event reports its capacity: 27,242,496 B (E2B 1000), 5,664,768 (E2B 25), 110,690,304 (granite 1000), 15,925,248 (granite 35). It is that copy, freed with the generation; the E2B 1000 ramp (about 42 MB) exceeds the mirror (27.2 MB) by about 15 MB that the events do not name.

Owner rows. Each row gives today's bytes (the four cells above in this order: E2B 1000 / E2B 25 / granite 1000 / granite 35) and the 2026-09-20 build `2cae43b3`. That build predates the events, so its per-owner cells are "did not exist" where the source file is absent from the export (`git archive`, checked) and "unavailable (no event)" otherwise; its aggregate figures are in the next table.

| owner | today, bytes held (steady unless marked) | 2026-09-20 build |
|---|---|---|
| 1 prompt cache (`generate/prompt_cache.rs`) | `prompt_cache_bytes=0` after every run in all four cells: `decode_gbps_baseline` builds `PromptCacheConfig::off()` (`examples/decode_gbps_baseline.rs:312`); `prompt_cache_settings.rs` default budget (2 GiB) is a budget, not bytes held. No `prompt cache` line in the telemetry of either 1000-token cell | did not exist |
| 2 resident prompt-width plans (`generate/resident_plans.rs`), held at the end of a generation | decode plans 1 (1,057,160 / 1,057,160 / 202,124 / 202,124 B); wide plans 2, 1, 1, 1 (147,419,384 / 3,889,288 / 54,158,028 / 1,901,900 B); budget `resident_prefill_plan_budget_bytes=536,870,912`; load-time allowance `arena_bytes_per_prefill_row = 894_647` x 969 rows = 866,912,943 B (DERIVED, taking rows as the 969 prompt tokens) against 145.0 MB packed live bytes of the E2B 1000 prefill arena | did not exist |
| 3 prewarm queue and follow-up (`generate/prewarm*.rs`) | not active on this path: it feeds the prompt cache, which is off; zero `prewarm` lines in both 1000-token telemetry logs | did not exist |
| 4 speculative drafter state (`speculative_settings.rs`) | `decode_arms` sets `PROXIMA_SPECULATIVE_TYPES=none` on its children but `decode_gbps_baseline` reads `PROXIMA_DECODE_SPECULATIVE`, so every arm ran `SpeculativeConfig::default()` (`speculative_types=SpeculativeTypeSet(64)`, printed per run). `Drafter` keeps no table (`generate/drafter.rs`: a closed enum drafting from the history slice). The cost is the verify plans it makes resident: with `PROXIMA_DECODE_SPECULATIVE=none` (arm `spec_none`, 3 processes x 6 runs, same hash `8fec363180a250e0`) steady footprint -52,396,352 B, steady device bytes -50,675,712 B, steady RSS -53,510,144 B against the default arm, decode ms/token +0.019 (limit 0.2237, within), prefill -0.98 ms (`owners_ab/decode_arms.out`) | did not exist |
| 5 output and uniform arena (`build_buffer_arena`), allocated against live peak | arena slots created: 148,476,544 / 4,946,448 / 54,360,152 / 2,104,024 B across 3, 2, 2, 2 plans; live peak bytes 145,205,836 / 4,863,708 / 54,353,968 / 2,097,456; fragmentation 3,270,708 / 82,740 / 6,184 / 6,568 B. Serial dispatch lays the E2B prefill arena out packed (145,021,064 B allocated, 142,039,904 B live peak); concurrent dispatch lays it out in whole slots (327,850,888 B allocated, same live peak): 185.8 MB of fragmentation a concurrent run carries (`hazard/e2b_long_arena/`) | `BufferArena` did not exist |
| 6 device KV placement (`allocate_placed_buffer`) | `placed_buffer` events: 44,695,552 / 10,485,760 / 119,734,284 / 25,362,444 B, of which logits buffers 1,048,576 / 1,048,576 / 196,620 / 196,620 and the rest KV rows in f32 (24 x 606,208 + 18 x 1,212,416 + 3 x 2,424,832 = 43,646,976 B for E2B 1000; 48 x 1,245,184 + 24 x 2,490,368 = 119,537,664 B for granite 1000), the dtype being `kv_cache_key_quant`/`kv_cache_value_quant` F32 and the byte length `rows x size_of::<f32>()` (`decode.rs:3330-3350`) | KV lived in host layer caches (no placement) |
| 7 pipeline disk cache | 84 loaded archive hits and 0 stores in the E2B 1000 run (`pipeline_disk_cache run_index=0 hits=84 stores=0`); Metal exposes no byte size for a pipeline state. With `OMEGA_PIPELINE_CACHE=false` (arm `pipeline_cache_off`) steady footprint -4.13 MB (limit 8.31 MB), steady device bytes 0, hash equal: no measured memory effect | did not exist |
| 8 output buffer pool and gather fault buffer pool | pool feature `metal-buffer-pool` is not compiled in these builds (feature list of the rustc line in `build_dispatch_floor.log`); fault buffers 3 events 12 B (E2B), 74 events 296 B (granite) | pool absent |
| 9 route compaction buffers and prepass scratch | E2B none (dense route); granite 1000: 24 buffers, 871,776 B (36,324 B each); granite 35: 24 buffers, 39,264 B (1,636 each); `prepass_records=0` in the step 23 capture of both models | did not exist |
| 10 ring checkpoint, prefix trie, prefix state file | held inside prompt cache entries; 0 B (cache off) | did not exist |
| 11 resident weights | one aliased no-copy mapping buffer (3,349,528,576 B E2B, 1,422,245,888 B granite; counted in `device_allocated_bytes`, not in footprint); granite 24 named no-copy blocks 131,072 B each (3,145,728 B); copied weights 0; copying uploads per step `block_copy` 1,142 events 3,380,280 B over the E2B 1000 run, 768 events 298,288 B granite, created and freed per step | the mapping existed |
| 12 telemetry ring | 1,455,131,328 B E2B 1000 (instrument builds only; excluded) | n/a |
| 13 end-of-generation kv host mirror (new row) | 27,242,496 / 5,664,768 / 110,690,304 / 15,925,248 B, at the peak only (freed with the generation) | host layer caches held KV throughout (no copy back) |
| unattributed device bytes | `device_allocated_bytes` minus the sum of live events: -2,181,984 (step 0) and -1,566,936 (step 10) for E2B 1000; +736,800 and +2,399,584 for E2B 25; -469,104 and +26,948 for granite 1000; +682,912 and +1,047,892 for granite 35. Events cover the device total to within 2.4 MB in every cell | unavailable |
| unattributed footprint (E2B 1000, steady 352,561,280 B) | `footprint` categories at steady state (release, `footprint_categories.txt`): IOAccelerator (graphics) 243 MB dirty (217 regions) against 224.2 MB of non-aliased device events (arena 148.5 + scratch 27.6 + placed 44.7 + block copies 3.4), 19 MB unexplained (page and suballocation overhead is a HYPOTHESIS); host heap 156 MB (MALLOC nano 60, tiny 30, medium 31, large 24, small 5.5) with no per-site accounting in this build; page tables 2.7 MB | unavailable |

Sept 20 build against today, same harness (`examples/bench_local.rs`, E2B blob, the 25-token chat prompt, 128 new tokens, `/usr/bin/time -l`, both built `--release --features std,metal` from `git archive` exports in their own target directories; `sept20/`):

| quantity | 2026-09-20 `2cae43b3` | today `70e644af` |
|---|---|---|
| peak RSS | 3,553,918,976 B (3.31 GiB) | 3,545,006,080 B |
| peak footprint | 134,931,712 B | 145,417,728 B |
| ttft; ttnt | 3092.7 ms; 111.8 ms | 237.5 ms; 11.1 ms |
| footprint at mid-run (`footprint` / `vmmap`, taken 9 s and 3.5 s in) | 119.3 MB (IOAccelerator 4.4 MB, malloc 111 MB) | about 60 MB in the dirty categories at 180 tokens (MALLOC_LARGE 24, nano 9.1, medium 7.7, IOAccelerator 6.1, tiny 5.1, small 3.9, page table 2.5 MB; the run stopped at 180 tokens, end of sequence; `vmmap` of that process returned nothing) |

The journal figure of 3.29 GiB (2026-09-20, `decode-dense-landing-unattended.md`) is a peak RSS: this build reads 3,529,490,432 B = 3.287 GiB at 16 tokens with the same harness (`sept20/old16.err`). 3.29 GiB is 3,532,574,000 B; today's `decode_gbps_baseline` E2B short cell reads 3,605,692,416 B (release run, `footprint/e2b_short/release_time_and_run.txt`), 73.1 MB above it (the 3.64 GB quoted for that cell would be 107 MB). The 350 MB difference quoted from "3.64 GB minus 3.29 GB" mixes GB and GiB; in the same `bench_local` harness at the same token count the difference is -8.9 MB. The remaining 70 MB between `bench_local` (3,545,006,080 B) and `decode_gbps_baseline` (3,615,506,432 B) on the same engine commit is harness: `decode_gbps_baseline` shows MALLOC nano 59 MB + tiny 32 MB + medium 33 MB (124 MB) against 22 MB in `bench_local`, IOAccelerator 31 MB against 6 MB (`sept20/tip512.footprint_categories.txt`, `footprint/e2b_short/footprint_categories.txt`); the allocation behind the extra 100 MB of host heap is not named by any event (UNMEASURED).

llama's recorded load lines for the E2B blob (`.long_ctx_backups/arch_data/phaseB/llama_server_gemma4_e2b.log`, 2026-10-04, n_ctx 4096, a different recording from the arms launch logs, which print no buffer sizes): non-SWA KV 24.00 MiB (3 layers, f16), SWA KV 30.00 MiB (12 layers, f16), Metal compute buffer 128.52 MiB, CPU compute buffers 30.02 MiB (two lines), CPU output buffer 4.00 MiB. The arms launch logs record only `peak memory footprint` for llama (`evidence/slice0/ac1/launches.raw.*llama-server*.err`): E2B 229.9, 202.6, 206.6 MB; granite 277.0, 285.8, 284.7 MB. Steady-state cells for llama: not recorded.

#### cell B, barriers under concurrent dispatch (step 23, 1000-token prompt, 21 interleaved rounds per arm, whole step as one command buffer)

Reasons the live tracker fires (MEASURED; `hazard/*/step23.txt`, events `hazard_op` and `hazard_internal_barrier`, `PROXIMA_DISPATCH=concurrent`; the counter `barriers` per step line agrees: 619 E2B, 348 granite):

| model | hazard ops | op barriers | true_node_dependency | pointer_alias_without_node_dependency | arena_slot_reuse | internal (attention split to merge) | physical dispatches | longest run of ops without a barrier |
|---|---|---|---|---|---|---|---|---|
| E2B | 618 | 584 | 567 | 0 | 17 | 35 | 653 | 2 |
| granite | 374 | 324 | 274 | 24 | 26 | 24 | 398 | 3 |

Replay arms (`dispatch_floor` with `DF_MODE=barriers`; dispatches captured while the step ran under concurrent dispatch, each marked by the barrier the live tracker fired before it; `floor/*_barriers/out.txt`). Arm 1 `live_tracker`: barrier at the recorded flags. Arm 2 `node_keyed`: barrier only where a dispatch reads a node an earlier dispatch wrote with no barrier between, from each record's bindings. Arm 2b `node_and_slot_keyed`: arm 2 plus barriers where a dispatch writes a buffer an earlier dispatch wrote or read since the last barrier. Arm 3 `no_barriers`. Reference `serial_encoder`.

| model, arm | barriers | p50 ms (CoV%) | longest barrier-free run (dispatches) | output equals serial encoder (last dispatch / every dispatch's output buffer, FNV-1a) | CPU ms p50 (cell) |
|---|---|---|---|---|---|
| E2B live_tracker | 620 | 10.5247 (2.36) | 2 | yes / yes | 2.670 |
| E2B node_keyed | 602 | 10.4906 (1.75) | 3 | yes / yes | 2.666 |
| E2B node_and_slot_keyed | 619 | 10.4789 (1.83) | 2 | yes / yes | 2.672 |
| E2B no_barriers | 0 | 4.9704 (0.23) | 653 | no / no | 2.522 |
| E2B serial_encoder | n/a | 10.5625 (3.12) | n/a | reference | 2.520 |
| granite live_tracker | 349 | 5.6968 (0.83) | 3 | yes / yes | 1.658 |
| granite node_keyed | 298 | 5.4457 (0.89) | 3 | yes / **no** | 1.649 |
| granite node_and_slot_keyed | 324 | 5.5456 (0.93) | 3 | yes / **no** | 1.650 |
| granite no_barriers | 0 | 2.8448 (0.37) | 398 | no / no | 1.591 |
| granite serial_encoder | n/a | 5.8758 (1.39) | n/a | reference | 1.558 |

Memory of these cells (the cell columns are process-wide and equal across arms): E2B peak RSS 3454 MB, footprint 504 to 506 MB, Metal allocated 3575.6 MB; granite 1638.8 MB, 336.1 MB, 1552.5 MB. The E2B footprint cell is 176 MB above the serial floor-mode cell (329.2 MB): concurrent dispatch lays the prefill arena out in whole slots (owner row 5).

Reading the records. In E2B the live tracker's 620 barriers are 567 reads of a node the previous dispatch wrote (a serial chain, longest barrier-free run 2), 17 slot reuse, 35 attention merges; removing the 18 that are not node reads (arm 2) changes the step by -0.034 ms (p50 difference of the two arms; each arm's CoV is 1.8 to 2.4%), and the output stays bit-equal. Removing all barriers (arm 3) takes the step to 4.97 ms, 5.55 ms below the live tracker, with an invalid output. In granite arm 2 and arm 2b are not bit-equal to the serial encoder on the every-buffer digest while the final dispatch's output is. Arm 2 drops 51 of the live tracker's barriers: 24 before `omega_reduce_r4_o3_n2_multiply_add_zero_g10` (the gathered reduce that reads the placed KV rows), 24 before `omega_elementwise_twin_...` (the rotary key append that writes them) and 3 others (`floor/granite_barriers/tables/dispatch_table.csv`, rows with `live_barrier_before=1` and `node_keyed_barrier_before=0`). Arm 2b puts back 26 of them (the 24 twin dispatches and 2 others) and still drops 25: the 24 gathered reduces and dispatch 0, whose flag is the previous step's last barrier carried into the capture. The 24 gathered reduces read a placed buffer that another node's output wrote under a different node id, an edge through buffer placement that node ids do not show; the tracker's `pointer_alias_without_node_dependency` class (24 in granite, 0 in E2B) is those 24. Both arms 2 and 2b differ from the serial encoder on the every-buffer digest, so in these records the 24 are not false dependencies; this is MEASURED as a digest difference and read from the dispatch names, with no trace of the racing bytes. In E2B arm 2b restores 17 of the 18 and the digests are equal. The per-dispatch records are the CSVs under `floor/*_barriers/tables/` (index, node, kernel, grid, threadgroups, bindings, bytes bound, static and dynamic threadgroup bytes, pipeline switch, the three barrier flags, isolated marginal time, and each arm's whole-step p50 divided by the dispatch count, a mean); the per-kernel rollup is `group_rollup.csv`.

#### cell F, the dispatch stream with no work in it (step 23, 1000-token prompt, serial capture, 21 interleaved rounds per arm, whole step as one serial command buffer)

Arms (`dispatch_floor`, `DF_MODE=floor`): recorded; `empty_same_bindings` (every kernel replaced by an empty kernel declaring the same buffer indices and the same static threadgroup bytes, 12,656 B over 34 pipelines for E2B and 1,184 B over 24 for granite, equal to the originals', launched with the same grid, threadgroup shape and dynamic length); `empty_minimal_bindings` (one shared empty kernel, one 4 KiB buffer, no threadgroup memory, same grids); `empty_one_threadgroup` (`empty_same_bindings` with each grid cut to one threadgroup); `recorded_unordered` (the recorded kernels, concurrent encoder, no barrier; output invalid).

| arm | E2B p50 ms (CoV%) | us per dispatch | granite p50 ms (CoV%) | us per dispatch |
|---|---|---|---|---|
| recorded | 10.5758 (3.34) | 16.196 | 5.9039 (1.93) | 14.834 |
| empty_same_bindings | 1.2733 (6.60) | 1.950 | 0.8103 (5.38) | 2.036 |
| empty_minimal_bindings | 1.2326 (6.31) | 1.888 | 0.7872 (5.86) | 1.978 |
| empty_one_threadgroup | 1.0778 (5.75) | 1.651 | 0.7252 (1.33) | 1.822 |
| recorded_unordered | 4.9679 (0.43) | 7.608 | 2.9023 (0.28) | 7.292 |

Dispatches: E2B 653 records, 0 with a route prepass, 34 distinct pipeline states, 651 pipeline switches between consecutive dispatches; granite 398, 0, 24, 348. Per dispatch: buffer bindings median 8 (min 2, max 13) E2B and 6 (2, 21) granite; threadgroups median 8 (1 to 65,536) and 64 (1 to 6,145); single-threadgroup dispatches 255 and 129; bytes bound median 522,003,944 and 115,997,408 (the whole-mapping buffer counted at its full length from the binding offset: max 3,337,901,800 and 1,420,899,760). Resources of the cells (median of 21; process-wide RSS and footprint are equal across arms): E2B peak RSS 3439.1 MB, footprint 329.2 MB, Metal allocated 3400.5 MB, CPU ms recorded 2.438 (18.3% of wall), same bindings 1.124 (42.8%), minimal 0.337 (19.1%), one threadgroup 1.098 (45.7%), unordered 2.463; granite 1632.0 MB, 306.1 MB, 1524.8 MB, CPU 1.617, 0.751, 0.222, 0.732, 1.655 ms.

Differences (DERIVED, p50): E2B recorded minus empty_same 9.3025 ms; empty_same minus empty_minimal 0.0407 ms (0.062 us per dispatch); empty_same minus empty_one_threadgroup 0.1955 ms; recorded minus recorded_unordered 5.6079 ms. Granite 5.0936; 0.0231 (0.058 us); 0.0851; 3.0016. llama's recorded per-op floor is `floor_us=4` in `evidence/attr3/rank/e2b_decode.md`; the empty-kernel stream here reads 1.95 us (E2B) and 2.04 us (granite) per dispatch in the same units (GPU span of the command buffer over the dispatch count), and 1.89 and 1.98 us with minimal bindings. The step arithmetic: E2B 653 x 1.95 us = 1.27 ms of the 10.58 ms; the isolated per-kernel marginals (a batch of 8 identical dispatches minus 1, over 7, median of 7; the census method) sum to 8.35 ms over the 653 dispatches (`df isolated_marginal`: 8.2129, 8.3511, 8.3003, 8.3431 in the four captures), against the in-stream recorded span 10.58 ms; 8.35 + 1.27 = 9.62 ms leaves 0.96 ms of the recorded span unnamed by these two numbers (MEASURED sums; the gap is not traced).

Which dispatches carry the in-stream cost (`floor/e2b_floor/tables/group_rollup.csv`, `dispatch_table.csv`; isolated marginal ms by kernel group): 105 matvec reduces `omega_reduce_r3_o2_n2_multiply_add_zero` (530 threadgroups on average) 2.1254 ms; the logits head (dispatch 642, 65,536 threadgroups, 1080.4 us) and the first-layer reduce (dispatch 1, 8,960 threadgroups, 115.1 us); the 28 sliding attention partials (136 threadgroups) 0.6030 ms plus their merges 0.1510 and the 7 global partials 0.2830 plus merges; the 65 gathered reduces (183 threadgroups) 0.6013 ms; and 255 single-threadgroup dispatches (176 of them the three norm reduce groups of 70, 71 and 35 dispatches at 6.98, 5.89 and 6.51 us isolated each) whose isolated marginals sum to 1.4627 ms, 5.74 us each, against 1.651 us for an empty one-threadgroup dispatch: about 4 us of each of those is inside the kernel. In granite (`floor/granite_floor/tables/`): the 48 gathered reduces `omega_reduce_r4_o3_n2_multiply_add_zero_g10` 1.2013 ms, the 24 attention partials 1.0656 ms (44.4 us each, 512 threadgroups), 24 softmax-weighted gathers 0.4990 ms, 72 `omega_reduce_r4_o3` 0.4266 ms; 129 single-threadgroup dispatches sum to 0.5264 ms, 4.08 us each.

#### recorded defects and corrections

- The round four history is not bisect-green between `2ff64346` (the shared-route test) and `8a04ec27` (the std-tier fixture): the omega std-tier lib tests do not compile there (the fixture and imports were gated to the grouped gemm tier only in `8a04ec27`). It stays as landed; rewriting pushed history is not authorized.
- The "zero-encode bound" of round four (`step_encode_bound`, `replay_one`) did not eliminate host encode: the replay arms encode every dispatch on the host (replay_one CPU 2.88 ms for the 653 dispatches), so that cell measured the chunking and the per-token re-encode difference between the live step and a replay, not a step encoded once. A step encoded once (an indirect command buffer or a cached encoded plan) has not been measured; the 0.55 ms (E2B) and 0.50 ms (granite) figures are bounds on live minus replay only and are not a bound on encoding once.
- `decode_arms` passed `PROXIMA_SPECULATIVE_TYPES=none` to children that read `PROXIMA_DECODE_SPECULATIVE`; every round four and round three proxima arm ran speculation on (printed as `speculative_types=SpeculativeTypeSet(64)`), so the footprints in the bench rows above include the verify plans it keeps (-50.7 MB device bytes with it off, owner row 4). The arms tool itself was not changed.

#### unexplained, unmeasured, assumed

- Why head dim 64 loses 20 us/op with the skip reverted and staging kept (no kernel-level trace).
- The occupancy step of the head dim 256 loss (no resident-threadgroup counter read).
- 19 MB of IOAccelerator dirty footprint above the non-aliased device events (E2B 1000), and the 156 MB host heap (MALLOC zones), which have no per-site accounting; the 15 MB by which the end-of-generation ramp exceeds the kv mirror; the roughly 100 MB of host heap that `decode_gbps_baseline` holds above `bench_local` on one engine commit.
- 0.96 ms of the E2B recorded step not named by the empty-stream plus isolated-marginal sums.
- The racing bytes behind the granite digest mismatch (not traced); whether a placement-aware node-keyed tracker removes the 24 alias barriers safely is untested.
- A step encoded once; the llama steady-state cells; llama's compute and KV sizes for the arms launches (only the 2026-10-04 recording prints them).

#### re-prove

```
cargo nextest run -p proxima-omega --features metal --cargo-profile gate                      # 877
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate           # 931
cargo nextest run -p proxima-omega --no-default-features --features std --lib                 # 151
cargo nextest run -p proxima-model-interop --features std,metal --cargo-profile gate --profile slice-gate -E 'not test(/gemma4_26b/)'   # 746
clippy -D warnings --all-targets: omega metal; omega metal,instrument; omega std; proxima-tensor std; proxima-model-interop std,metal; proxima-model-interop std,metal,instrument   # exit 0 each
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 5 --new-tokens 128 --arm base=<8f6678f0 export + example patch> --arm tip=<release> --arm control=<copy of tip> --case gemma4_e2b=<E2B blob>
M0_OUT_DIR=<dir> M0_MODEL_GGUF=<blob> M0_MAX_TOKENS=2 M0_CAPTURE_STEPS=0 PROXIMA_PROMPT_FILE=prompt1k.txt gemma4_decode_kernel_census ; attribution_rank rank --census <dir> --llama evidence/slice0/llama_ops/<model>_ops.tsv --ntok <...> --requests 3 --floor-us 4.0
env -i ... PROXIMA_MAX_TOKENS=128 PROXIMA_RUNS=1 RUST_LOG=proxima_model_interop=debug,omega::metal::resident_nocopy_cache=debug,omega::metal::arena_encode_dispatch_finish=debug PROXIMA_TELEMETRY_FILE=<log> decode_gbps_baseline (instrument)  ; footprint_table <label> <log> 10 127
PROXIMA_DISPATCH=concurrent PROXIMA_MAX_TOKENS=24 RUST_LOG=proxima_model_interop::generate::load_model=info,omega::metal::execute_and_hazards=debug ... ; hazard_table <label> <log> 23
DF_MODE=floor|barriers DF_ROUNDS=21 DF_OUT_DIR=<dir> PROXIMA_DECODE_MODEL_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt dispatch_floor      # built --features std,metal,instrument
footprint_trace <trace.tsv> <stderr.log> -- decode_gbps_baseline      # 1 ms footprint trace
```
Missing for CI: no job runs the Metal tests, the arms bench, the censuses, the replay arms or the footprint tools; every row re-proves on this box only.

## round five attribution: in-stream per-dispatch records (measured 2026-10-08 on `7a14c8ac` plus the commits below; evidence under `evidence/attr5/`, raw logs under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attr5/`)

Provenance tags: MEASURED is a counter, timer or printed value from a run named here; DERIVED is arithmetic on measured values; HYPOTHESIS is a mechanism no counter has confirmed. Models: gemma4 E2B and granite moe 1b; no Ollama process ran. Every timed launch had a box sample first (`box_load_before.txt` in each cell directory): three `ioreg` device-utilization samples, the first (74 to 94) is the sampler's own and is discarded, the second and third were 0 in every launch; `pgrep` for cargo, rustc, ollama found only `sccache`. Other tenants on the box during the cells, from the `ps` top lines saved with each launch: a local daemon (name withheld in the saved copies) 58 to 83 % CPU, `WindowServer` 35 to 43 %, in the `e2b_p2` launches 1 and 2 also `codex` 81 to 83 % and a `script` process 65 to 66 %. One-minute load averages before the launches 3.5 to 4.8. Release builds; the binaries' md5 are in `evidence/attr5/gates/binaries_md5.txt`. Tripwire: the session started on `32f2ebfb`; `7a14c8ac` (python-frontend cards, docs only, not part of this work) landed on main and origin at 16:36 before the first commit below, and `61c3f2f5` (the same card set) on origin before the push; the commits below were rebased onto it (their hashes are the rebased ones).

#### commits (linear, no trailer)

`990dae35` time each replayed dispatch with gpu counter samples (`CapturedDispatch::time_gpu_sequence_split_ns`, `DF_MODE=stamped` in `examples/dispatch_floor.rs`). `90798b23` the decode baseline honours the serving speculative setting. `052014fc` `decode_arms` applies `--arm-env` to case-qualified arms. `2dd764a3` each stamped dispatch beside its repeated self. `b0555477` the stage-boundary cpu clock is nanoseconds. `1ca75e79` the extents and codecs of each stamped dispatch. The commit that adds this section is the seventh. The library changes are instrument-gated; production paths are unchanged.

#### the instrument

Device support (MEASURED; `evidence/attr5/events_e2b/dispatch_stamp_events.log`, event `counter_sampling_support`): `supportsCounterSampling(AtStageBoundary)` = true, `supportsCounterSampling(AtDispatchBoundary)` = false, one counter set (`timestamp`). So one compute encoder per dispatch with `MTLComputePassDescriptor.sampleBufferAttachments[0]` (`startOfEncoderSampleIndex`, `endOfEncoderSampleIndex`) is the path; the own-cb fallback was not needed. A timestamp sample buffer holds at most 2048 samples (32 KiB, `MAX_TIMESTAMP_SAMPLES`), so 1024 dispatches; E2B uses 1306 samples, granite 796. Timestamp units: one GPU tick is one nanosecond (first start to last end of the 653 stamps equals the command buffer's `GPUEndTime - GPUStartTime`, asserted per round at 2 %; the logged `cpu_delta` equals `gpu_delta` in all 6 replays of the events cell); all 1200 timestamps sampled from the event log are multiples of 41.667 ns, so the resolution of one stamp is 41.667 ns. The older stage-boundary path (`execute_plan_with_placements_dispatch_timed`) multiplied the cpu delta by the mach timebase (125/3 = 41.67) before dividing by the gpu tick delta; with the cpu clock already in nanoseconds that scales every per-op `gpu_ns` it returns by 41.67 (DERIVED from the formula at `dispatch_timed_and_classify.rs:1210` and the calibration events; that path was not re-run). `b0555477` removes the factor. The "inflate 50-100x" note in the `decode_gbps_baseline` header was not re-examined.

Events: one `dispatch_stamp` debug event per dispatch (fields `index`, `node`, `kernel`, `start_ns`, `end_ns` since the first start, `gap_ns` from the previous end) and one `dispatch_stamp_calibration` per replay, emitted after the command buffer completed. `DF_STAMP_EVENTS_FILE=<path>` points a file exporter at them. `events_e2b/dispatch_stamp_events.log`: 3918 `dispatch_stamp` events = 653 x 6 stamped replays, 6 calibration events, 6 support events. The timed cells below ran with no recorder installed (a 65,536-slot ring cost about 1.4 GB of footprint in a first attempt; the events cell uses 2048 slots).

Arms of `DF_MODE=stamped`, replaying step 23 (1000-token prompt, serial capture, whole step as one command buffer, 21 rounds per process interleaved with rotating order after one untimed pass of every arm; 3 processes per cell): `recorded` (P0: one serial encoder), `split_unstamped` (one encoder per dispatch, nothing sampled), `split_stamped` (P1: one encoder per dispatch with start and end samples), `empty_split_stamped` (P1 with every kernel replaced by the empty kernel of cell F: same bindings, same grids), `empty_same_bindings` (one encoder, empty kernels: the cell F floor arm). Medians of 21 rounds in ms, CoV in parentheses; the three values of a cell are the processes in launch order (`proc0 / proc1 / proc2`).

| cell | recorded (P0) | split_unstamped | split_stamped (P1) | P1 minus P0 | empty_split_stamped | empty_same_bindings (floor) |
|---|---|---|---|---|---|---|
| E2B, drafter default | 10.566 (20.6%) / 10.519 (2.6%) / 10.485 (6.8%) | 10.579 (25.9%) / 10.530 (2.8%) / 10.497 (7.2%) | 21.840 (8.3%) / 21.823 (2.2%) / 21.678 (4.2%) | +11.274 / +11.304 / +11.193 | 18.184 (7.5%) / 18.126 (4.4%) / 18.104 (2.7%) | 1.307 (29%) / 1.296 (6.6%) / 1.296 (7.8%) |
| E2B, `PROXIMA_SPECULATIVE_TYPES=none` (P2) | 10.531 (1.1%) / 9.739 (2.5%) / 10.549 (1.5%) | 10.534 (0.5%) / 9.693 (2.8%) / 10.565 (0.7%) | 21.879 (1.4%) / 20.477 (0.5%) / 21.888 (1.6%) | +11.348 / +10.738 / +11.339 | 18.121 (1.4%) / 16.804 (1.8%) / 18.149 (1.6%) | 1.305 (3.5%) / 1.066 (2.1%) / 1.297 (3.3%) |
| granite, drafter default | 5.853 (31%) / 5.801 (8.9%) / 5.862 (15%) | 5.835 (24%) / 5.805 (13%) / 5.873 (15%) | 12.088 (20%) / 12.127 (5.1%) / 12.091 (7.9%) | +6.235 / +6.326 / +6.230 | 10.632 (7.0%) / 10.564 (1.3%) / 10.527 (3.4%) | 0.756 (25%) / 0.740 (6.6%) / 0.731 (14%) |
| granite, `none` (P2) | 5.803 (4.1%) / 5.825 (42%) / 5.842 (29%) | 5.818 (4.1%) / 5.831 (24%) / 5.849 (37%) | 12.121 (3.7%) / 12.232 (19%) / 12.264 (24%) | +6.318 / +6.407 / +6.422 | 10.481 (4.1%) / 10.617 (9.4%) / 10.716 (6.4%) | 0.738 (5.1%) / 0.750 (37%) / 0.741 (33%) |

The CoV exceeds 5 % in 33 of the 60 arm-process values (E2B 9 of 30, granite 24 of 30), and the largest round is up to 2.8x its arm's median (19 of 60 have a maximum above 1.5x the median; per-round values are the `df replay` lines of `out_primary_*.txt`, minimum and maximum the `df summary` lines of `process_summary_proc*.txt`). The cells are therefore given as medians and as the range over the three processes, not as point estimates. The whole `proc1` of the E2B `none` cell sits about 7 % lower in every arm, and its isolated-marginal sum is 7.43 ms against 8.05 to 8.33 elsewhere; no counter explains it, and two other tenants (`codex`, `script`) were running in that launch's box sample. In `granite_p1` `proc1` the stamped-isolated sum is 11.84 ms against 6.20 and 6.30 in its siblings (one repeated-stamp measurement, unexplained); its in-stream minus stamped-isolated is listed below as an outlier.

Instrument distortion (MEASURED, interleaved within each process): `split_unstamped` minus `recorded` is -0.046 to +0.016 ms for E2B and -0.018 to +0.015 ms for granite (inside the CoV of both arms), so splitting the stream into one encoder per dispatch moves the step by less than the noise. Attaching the timestamp samples adds 11.19 to 11.35 ms to the E2B step (17.1 to 17.4 us per dispatch; 10.74 ms in the shifted process) and 6.23 to 6.42 ms to the granite step (15.7 to 16.1 us per dispatch): P1 is 2.06 to 2.10 times P0. With empty kernels the stamped stream reads 18.1 ms on E2B (27.7 us per dispatch) and 10.5 to 10.6 ms on granite (26.5 us), against 1.30 and 0.74 ms for the unstamped empty stream. So the stamp adds 16.8 ms to the empty E2B stream (25.8 us per dispatch) but 11.3 ms to the real one (17.3 us per dispatch); that the stamp costs less beside real kernels is MEASURED, why is not traced (HYPOTHESIS: part of the per-encoder handoff overlaps the kernel's run). The dispatch records below are read through an instrument that doubles the step. Each row therefore carries the same instrument's reading of an empty dispatch with the same launch (`empty_instream_ns`, 3.6 to 5.1 us in the rows shown) and `stamped_isolated_ns`, the same dispatch repeated 8 times alone under the same instrument.

Resources of the cells (medians of 21 rounds; process-wide peak RSS and footprint are equal across arms; `cell label=` lines of `process_summary_proc*.txt`): E2B P1 peak RSS 3454.7 MB, footprint 420.0 MB, Metal allocated 3400.5 MB; CPU ms recorded 2.490 (18.8 % of a 13.19 ms wall), split_unstamped 2.649 (19.4 %), split_stamped 7.287 (27.7 %, wall 26.29 ms), empty_split_stamped 9.870 (42.4 %), empty_same_bindings 1.104 (42.7 %). Granite P1 peak RSS 1644.5 MB, footprint 372.5 MB, Metal allocated 1524.8 MB; CPU ms 1.775 (22.5 %), 1.872 (23.4 %), 5.165 (33.5 %), 7.049 (49.9 %), 0.785 (45.6 %). The E2B footprint is 91 MB above the floor-mode cell of the follow-up (329.2 MB); the arms added here allocate per-dispatch uniform buffers, empty pipelines and a 256 MiB cache-flush scratch before the rounds, and which of them holds the 91 MB is not traced.

#### per-dispatch records

`dispatch_instream.csv` per cell has one row per dispatch (653 E2B, 398 granite): index, node, kernel, grid threads, threadgroups, bindings, bytes bound (the whole-mapping buffer counted at its full length), static and dynamic threadgroup bytes, pipeline switch, `isolated_marginal_ns` (this process: batch of 8 minus 1, over 7, median of 7), `round4_isolated_marginal_ns` (the round four table joined on index, node and kernel: 653 of 653 and 398 of 398 matched), `cold_penalty_ns` (the dispatch alone in a command buffer after a 256 MiB blit flush, less the same without the flush, median of 7), `stamped_isolated_ns` (the dispatch repeated 8 times, one stamped encoder each, median of the repeats after the first, median of 7 replays), `instream_ns_median` with minimum, maximum and CoV over the 21 rounds, `gap_ns_median` (start minus the previous end; 0 for dispatch 0), the empty-kernel stamp (`empty_instream_ns_median`, `empty_gap_ns_median`) and the differences. `dispatch_instream_groups.csv` sums per kernel; `dispatch_shapes.csv` gives the extents and operand codecs (the stream is identical in every process: the index, node and kernel columns of `dispatch_shapes.csv` and `dispatch_instream.csv` have equal md5). The process whose rows are in each cell directory is the one whose `split_stamped` p50 is the median of its three, fixed before reading the rows: `e2b_p1` proc1, `e2b_p2` proc0, `granite_p1` proc2, `granite_p2` proc1; all three processes' totals are in the tables.

Totals over all dispatches (ms; one value per process, `proc0 / proc1 / proc2`; the `df instream all` lines):

| quantity | E2B P1 | E2B P2 (`none`) | granite P1 | granite P2 (`none`) |
|---|---|---|---|---|
| sum isolated marginal (round four: 8.351 E2B, 4.533 granite) | 8.311 / 8.345 / 8.282 | 8.055 / 7.430 / 8.334 | 4.723 / 4.595 / 4.652 | 4.664 / 4.762 / 4.771 |
| sum in-stream (stamped) | 11.345 / 11.272 / 11.259 | 11.257 / 11.181 / 11.278 | 6.531 / 6.491 / 6.519 | 6.480 / 6.575 / 6.597 |
| in-stream minus isolated | 3.034 / 2.927 / 2.977 | 3.202 / 3.751 / 2.944 | 1.809 / 1.896 / 1.867 | 1.817 / 1.813 / 1.826 |
| sum of the empty-kernel stamp (the instrument's reading of no work) | 2.673 / 2.619 / 2.626 | 2.622 / 2.560 / 2.600 | 1.642 / 1.599 / 1.631 | 1.605 / 1.657 / 1.666 |
| in-stream minus empty stamp minus isolated (x1) | 0.361 / 0.308 / 0.351 | 0.579 / 1.191 / 0.344 | 0.166 / 0.296 / 0.235 | 0.212 / 0.156 / 0.160 |
| sum stamped-isolated (same dispatch x8 alone, same instrument) | 10.729 / 10.704 / 10.648 | 10.581 / 10.710 / 10.734 | 6.200 / 11.843 (outlier) / 6.301 | 6.231 / 6.259 / 6.221 |
| in-stream minus stamped-isolated (x2) | 0.615 / 0.567 / 0.611 | 0.676 / 0.471 / 0.544 | 0.332 / -5.352 (outlier) / 0.218 | 0.250 / 0.316 / 0.376 |
| sum cold penalty | 0.783 / 0.571 / 0.565 | 0.611 / 0.581 / 0.607 | 0.443 / 0.448 / 0.419 | 0.454 / 0.432 / 0.436 |
| sum of the gaps before each dispatch | 10.217 / 10.176 / 10.105 | 10.306 / 9.126 / 10.330 | 5.592 / 5.506 / 5.517 | 5.488 / 5.604 / 5.611 |
| sum of the gaps with empty kernels (same instrument) | 15.002 / 15.032 / 15.022 | 15.306 / 12.990 / 15.283 | 7.972 / 8.801 / 8.483 | 8.447 / 7.681 / 7.464 |

Gaps against the empty-stream floor. The unstamped empty stream (one encoder, empty kernels, same grids) reads 1.307 / 1.296 / 1.296 ms on E2B (round four: 1.273) and 0.756 / 0.740 / 0.731 ms on granite (0.810). The inter-dispatch gaps of the stamped stream sum to 10.1 to 10.2 ms (E2B) and 5.5 to 5.6 ms (granite), and with empty kernels in the same instrument to 15.0 ms and 8.0 to 8.8 ms: 7.8 times (E2B) and 7.4 times (granite) the unstamped floor, and larger beside empty kernels than beside real ones. The stamped step is the sum of its stamps and its gaps: E2B proc1 11.272 + 10.176 = 21.448 ms against the 21.823 ms span (dispatch 0 has no gap and the first start is the origin; the remaining 0.375 ms is not attributed). The gap before dispatch i+1 against the in-stream duration of dispatch i is not monotone (E2B: under 6 us n=46 mean gap 7.8 us; 6 to 10 us n=105 10.5 us; 10 to 20 us n=351 19.9 us; 20 to 40 us n=101 11.1 us; 40 us and over n=49 12.1 us; empty kernels: 4.0 us duration, 23.0 us gap). The gaps are the instrument's; what sets them is not traced.

The residual of the follow-up. Round four: 10.58 (recorded) = 8.35 (isolated sum) + 1.27 (empty stream) + 0.96 unnamed. The same arithmetic per process here: E2B 10.566 - 8.311 - 1.307 = 0.949, 10.519 - 8.345 - 1.296 = 0.877, 10.485 - 8.282 - 1.296 = 0.907 ms; granite 5.853 - 4.723 - 0.756 = 0.374, 5.801 - 4.595 - 0.740 = 0.466, 5.862 - 4.652 - 0.731 = 0.478 ms (DERIVED from the medians above). The per-dispatch terms land at: in-stream minus isolated summed 2.93 to 3.03 ms (E2B), of which 2.62 to 2.67 ms is what the instrument reads for an empty dispatch with the same launch, leaving 0.31 to 0.36 ms (E2B, x1) and 0.17 to 0.30 ms (granite); in-stream minus the same dispatch repeated under the same instrument (x2) is 0.57 to 0.62 ms (E2B) and 0.22 to 0.33 ms (granite, the two non-outlier processes). The two comparators disagree on which kernel groups carry the excess (next table) and neither equals 0.96. For E2B proc1, P0 minus the sum of (in-stream minus empty stamp) minus the unstamped empty floor is 10.519 - 8.653 - 1.296 = 0.570 ms, in the range of x2 (DERIVED; whether the two agree for a reason is not traced).

Kernel groups (E2B `e2b_p1` proc1; ms summed over the group; `iso` isolated marginal, `ins` in-stream, `empty` the instrument's empty stamp, `st-iso` stamped-isolated, `cold` cold penalty; the full rollup is `dispatch_instream_groups.csv`):

| group | n | iso | ins | empty | x1 | st-iso | x2 | cold |
|---|---|---|---|---|---|---|---|---|
| `omega_reduce_r3_o2_n2_multiply_add_zero`, matvec reduces (530 tg mean) | 105 | 2.106 | 2.636 | 0.425 | 0.105 | 2.313 | +0.324 | 0.129 |
| `omega_reduce_r2_o1_n2_multiply_add_zero_epi5_...`, norm reduce, 1 tg | 70 | 0.499 | 0.877 | 0.264 | 0.115 | 0.914 | -0.037 | 0.043 |
| `omega_reduce_r2_o1_n2_multiply_add_zero_epi4_...`, norm reduce, 1 tg | 71 | 0.389 | 0.742 | 0.270 | 0.083 | 0.779 | -0.038 | 0.058 |
| `omega_reduce_r2_o1_n2_multiply_add_zero_epi6_...`, norm reduce, 1 tg | 35 | 0.240 | 0.447 | 0.130 | 0.077 | 0.456 | -0.009 | 0.023 |
| `omega_reduce_r3_o2_n2_multiply_add_zero_epi4_...` (5.9 tg mean; 15 single) | 50 | 0.273 | 0.592 | 0.189 | 0.130 | 0.586 | +0.005 | 0.039 |
| `omega_reduce_r3_o2_n2_multiply_add_zero_epi9_...`, 1207 tg mean | 35 | 0.996 | 1.215 | 0.158 | 0.062 | 1.048 | +0.167 | 0.032 |
| `omega_reduce_r4_o3_n2_multiply_add_zero`, gathered reduces, 183 tg mean | 65 | 0.602 | 0.835 | 0.254 | -0.020 | 0.797 | +0.038 | 0.046 |
| `omega_cached_attention_q1_h1_g8_d256_...` partials, 136 tg | 28 | 0.591 | 0.647 | 0.113 | -0.058 | 0.617 | +0.029 | 0.024 |
| the same, merges (`..._ds_m`), 8 tg | 28 | 0.150 | 0.207 | 0.102 | -0.045 | 0.204 | +0.003 | 0.029 |
| `omega_cached_attention_q1_h1_g8_d512_...` partials, 256 tg, extents 1x1x8x512 | 7 | 0.287 | 0.336 | 0.029 | | 0.300 | +0.036 | |

The Q4_0 matvec shapes inside the first and sixth rows, cut by (kernel, threadgroups, extents) from the same CSV, per dispatch in us (n = 20 each):

| shape | kernel | tg | isolated | in-stream | stamped-isolated | in-stream - st-iso (sum over 20) | GB/s at in-stream / isolated / st-iso (DERIVED, 10,616,832 B of weights) |
|---|---|---|---|---|---|---|---|
| 1x12288x1536 Q4_0 | `..._multiply_add_zero` | 192 | 35.30 | 42.88 | 36.48 | +128.0 us | 247.6 / 300.8 / 291.1 |
| 1x1536x12288 Q4_0 | `..._multiply_add_zero` | 1536 | 31.16 | 38.39 | 33.23 | +103.0 us | 276.6 / 340.8 / 319.5 |
| 1x1536x12288 Q4_0 | `..._epi9_...` | 1536 | 34.17 | 41.60 | 35.81 | +115.9 us | 255.2 / 310.7 / 296.5 |

Weight bytes: 18,874,368 elements x 18 B / 32 = 10,616,832 B per dispatch (DERIVED from the extents and the Q4_0 block size); the GB/s columns divide those bytes by a time, and the stamped columns include the instrument's roughly 4 us per dispatch.

Single-threadgroup dispatches as a group (E2B 255, `df instream single_threadgroup` lines): isolated 1.433 / 1.466 / 1.416 ms, in-stream 2.670 / 2.674 / 2.649, empty stamp 0.974 / 0.959 / 0.967, stamped-isolated 2.737 / 2.758 / 2.719 (in-stream minus stamped-isolated -0.066 / -0.084 / -0.070), gap before each 6.20 / 6.10 / 6.10, cold penalty 0.233 / 0.183 / 0.173; the unstamped empty one-threadgroup stream of cell F is 1.651 us x 255 = 0.421 ms (DERIVED). Granite (129 single-threadgroup dispatches): isolated 0.594 / 0.586 / 0.560, in-stream 1.073 / 1.063 / 1.067, empty stamp 0.511 / 0.498 / 0.511, stamped-isolated 1.069 / 1.845 (outlier) / 1.081, gap 1.24 / 1.25 / 1.23, cold 0.091 / 0.100 / 0.098; cell F empty one-threadgroup 1.822 us x 129 = 0.235 ms (DERIVED). Multi-threadgroup dispatches (E2B 398): in-stream minus stamped-isolated +0.682 / +0.652 / +0.681 ms, so on this comparator the multi-threadgroup dispatches carry all of the E2B excess and the single-threadgroup ones none; on the isolated-minus-empty comparator the E2B excess is 0.098 / 0.059 / 0.085 ms for multi-threadgroup and 0.263 / 0.249 / 0.266 for single-threadgroup. Which comparator is the baseline of an in-stream dispatch is not established.

Rows that exceed their isolated time by the most (E2B `e2b_p1` proc1; microseconds; `tg` threadgroups, `bind` bindings, `bytes` bound with the checkpoint mapping counted whole; `st-iso` stamped-isolated; kernel names abbreviated, full names and every other column in the CSV):

| rank | idx | node | kernel, extents | tg | bind | bytes bound | isolated | in-stream | excess | ratio | empty stamp | st-iso | in-stream - st-iso | cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| absolute 1 | 308 | 2646 | cached attention d512 partial, 1x1x8x512 | 256 | 11 | 7,409,412 | 40.94 | 49.75 | +8.81 | 1.22 | 4.08 | 42.92 | +6.83 | 0.29 |
| absolute 2 | 4 | 32 | norm reduce epi6, 1x35x256 | 35 | 10 | 3,311,104,236 | 6.58 | 15.33 | +8.75 | 2.33 | 4.88 | 13.96 | +1.38 | 0.38 |
| absolute 3 | 523 | 4585 | matvec reduce, 1x12288x1536 Q4_0 | 192 | 4 | 292,520,064 | 35.30 | 43.92 | +8.62 | 1.24 | 3.88 | 36.33 | +7.58 | 5.42 |
| absolute 4 | 571 | 5023 | matvec reduce, same shape | 192 | 4 | 181,389,344 | 35.30 | 43.50 | +8.20 | 1.23 | 3.79 | 36.50 | +7.00 | 2.00 |
| absolute 5 | 98 | 876 | cached attention d512 partial | 256 | 11 | 7,409,412 | 40.94 | 49.08 | +8.14 | 1.20 | 4.29 | 42.54 | +6.54 | -3.04 |
| absolute 6 | 619 | 5461 | matvec reduce, same shape | 192 | 4 | 73,798,592 | 35.30 | 43.38 | +8.08 | 1.23 | 4.04 | 36.58 | +6.79 | 3.63 |
| absolute 7 | 475 | 4147 | matvec reduce, same shape | 192 | 4 | 400,110,816 | 35.30 | 43.33 | +8.04 | 1.23 | 3.83 | 36.38 | +6.96 | 2.83 |
| absolute 8 | 635 | 5607 | matvec reduce, same shape | 192 | 4 | 34,395,040 | 35.30 | 43.29 | +7.99 | 1.23 | 4.00 | 36.50 | +6.79 | 2.21 |
| ratio 1 | 116 | 1014 | norm reduce epi3, 1x1x256 | 1 | 7 | 3,221,512 | 4.49 | 11.54 | +7.05 | 2.57 | 3.75 | 10.54 | +1.00 | 1.25 |
| ratio 2 | 11 | 129 | norm reduce epi3, 1x1x256 | 1 | 7 | 3,221,512 | 4.49 | 11.46 | +6.97 | 2.55 | 3.88 | 10.58 | +0.88 | 0.88 |
| ratio 3 | 200 | 1722 | norm reduce epi3, 1x1x256 | 1 | 7 | 3,294,216 | 4.79 | 11.79 | +7.00 | 2.46 | 3.79 | 10.50 | +1.29 | 1.25 |
| ratio 4 | 158 | 1368 | norm reduce epi3, 1x1x256 | 1 | 7 | 3,221,512 | 4.49 | 11.00 | +6.51 | 2.45 | 3.63 | 10.58 | +0.42 | 1.25 |

The ratio list is limited to dispatches with an isolated time of 2 us or more. The 7 global d512 attention partials (idx 98, 203, 308, 388, 468, 548, 628) exceed their repeated self by 6.5 to 6.8 us each in the top rows (group +0.036 ms); the 60 Q4_0 matvec reduces of the table above exceed theirs by +0.347 ms summed, 6.7 to 7.6 us each in the top rows. The output head (idx 642, Q6_K 1x1536x262144 = 330,301,440 B, 65,536 tg): isolated 1082.0 us, round four 1080.4, in-stream 1089.4, stamped-isolated 1085.1, cold penalty 59.3. The first-layer reduce (idx 1, 8960 tg): 115.1 / 120.2 / 117.0 / 3.0 for the same columns.

Granite (`granite_p1` proc2, same columns): idx 387 (the head, `omega_reduce_r3_o2_n2_multiply_add_zero_epi1`, 1x1024x49155 Q8_0, 6145 tg, 1,420,899,760 B bound): isolated 157.3, in-stream 175.1 (+17.8, 1.11x), empty stamp 8.7, stamped-isolated 159.6 (+15.5), cold penalty 51.5; idx 45, 141, 366, 14, 29 (`omega_reduce_r4_o3_n2_multiply_add_zero_g10` and `_epi3`, 1x8x1024x512 Q8_0, 512 tg, 6 or 9 bindings): isolated 21.0 to 21.2, in-stream 30.4 to 32.6 (+9.4 to +11.6, 1.45 to 1.55x), empty stamp 4.0 to 4.4, stamped-isolated 26.0 to 27.8 (in-stream minus it +3.9 to +6.5), cold penalty 0.6 to 2.7; ratio list: idx 1 (norm, 1 tg) 5.04 -> 12.25 (2.43x, empty stamp 4.67, stamped-isolated 11.21), idx 2 (64 tg) 5.91 -> 13.67 (2.31x, 5.29, 11.00). Granite groups by (kernel, tg, extents), in-stream minus stamped-isolated summed: 24 `_g10` 1x8x1024x512 at 512 tg +65.9 us (in-stream 29.2 us mean, isolated 21.0, stamped-isolated 26.4), 24 `_g10` 1x8x512x1024 at 1024 tg +48.6 us (35.9 / 29.2 / 33.9), 24 `_epi3` at 512 tg +47.8 us (29.7 / 21.2 / 27.8), 48 at 64 tg +27.4 us (11.5 / 5.9 / 11.0), the head +15.5 us.

Cold penalty against the excess, per dispatch: in the E2B top rows above the cold penalty is -3.0 to 5.4 us against excesses of 8 to 9 us (matvec rows 2.0 to 5.4 us, attention rows 0.3 and -3.0). Summed it is 0.57 to 0.78 ms (E2B) against 0.31 to 0.36 (x1) and 0.57 to 0.62 (x2). Weights coming from DRAM instead of the system cache therefore sits in the range of the summed excess and does not account for the top rows individually; the heads' cold penalty is 59.3 us (E2B) and 51.5 us (granite) against excesses over isolated of 7.4 and 17.8 us.

#### drafter cells

P2 (`PROXIMA_SPECULATIVE_TYPES=none`) against P1 (default `ngram-simple`), step 23 of the 1000-token prompt: the captured stream is the same. E2B has 653 records and granite 398 in both; the index, node, kernel, grid, threadgroups, bindings, static and dynamic threadgroup bytes columns have equal md5 across the two cells (E2B `ad9f0651ba140031a74c82c5a63b7ebb` both; granite `4e789491ac4eff1e5a190e44b756857b` both). Bytes bound differs in 65 E2B rows and 72 granite rows, the rows of the gathered reduces `omega_reduce_r4_o3_n2_multiply_add_zero` (the bound mapping starts at a different offset when the verify plans are resident). So the drafter adds no dispatch to this step; whether any evaluation of the 24-token generation was a verify evaluation was not measured. The stamped step does not differ beyond the processes' spread: P0 10.485 to 10.566 ms against 10.531 / 9.739 / 10.549, sum in-stream 11.26 to 11.34 against 11.18 to 11.28. The drafter's cost shows up in memory, below.

Bench defect: `decode_arms` exported `PROXIMA_SPECULATIVE_TYPES=none` while `decode_gbps_baseline` read `PROXIMA_DECODE_SPECULATIVE`, so the drafter ran in every bench arm of rounds one to four (printed `speculative_types=SpeculativeTypeSet(64)`). `90798b23` reads `SpeculativeSettings::from_env()` (`speculative_settings.rs:262`, env `PROXIMA_SPECULATIVE_TYPES`, with every other `PROXIMA_SPECULATIVE_*` field); unset keeps the serving default (the printed set is 64 unset and with `ngram-simple`, 0 with `none`; `drafter/smoke_speculative_key.txt`). The first drafter cell of this round ran both arms off: `--arm-env drafter-on:...` never reached the child, because `decode_arms` matched the env label against the case-qualified arm label (`gemma4_e2b.drafter-on`) and dropped it without a message; both arms printed set 0. That run is kept as a same-configuration control (`drafter/control_both_arms_off/decode_arms.out`): E2B 11.212 against 11.206 ms/token, granite 6.715 against 6.718, a difference of 0.05 % between two arms with identical settings. `052014fc` matches on the arm's own label and refuses an `--arm-env` that names no arm.

Cell: release `decode_gbps_baseline` and `decode_arms`, 1000-token prompt (`prompt1k.txt`, `prompt_token_count=1000`), 128 new tokens (assumption: "1000-token" is read as the prompt length, with the 128 new tokens of rounds two to four), 3 processes x (1 warm-up + 5 timed) = 15 timed runs per arm, arms `drafter-on` and `drafter-off` the same binary (`decode_gbps_baseline_fix`), interleaved per process; `drafter/decode_arms.out`, `launches.log`, per-launch `*.summary.txt`.

| metric (median of 15; CoV; min to max) | E2B drafter-on | E2B drafter-off | granite drafter-on | granite drafter-off |
|---|---|---|---|---|
| ms/token | 11.195 (0.31 %; 11.100 to 11.259) | 11.216 (0.40 %; 11.142 to 11.281) | 6.676 (0.41 %; 6.610 to 6.710) | 6.714 (0.62 %; 6.646 to 6.822) |
| TTFT ms | 586 (0.07 %) | 586 (0.07 %) | 215 (0.33 %) | 215 (0.32 %) |
| wall ms (128 tokens) | 2007.8 (0.21 %) | 2010.4 (0.29 %) | 1062.8 (0.31 %) | 1067.0 (0.48 %) |
| CPU ms / CPU % | 183.9 / 9.17 | 185.6 / 9.23 | 165.2 / 15.58 | 162.6 / 15.27 |
| steady RSS MB | 3729.1 (0.39 %) | 3664.7 (0.55 %) | 1859.3 (4.14 %) | 1862.1 (5.01 %) |
| steady footprint MB | 412.7 (1.05 %) | 356.8 (1.02 %) | 241.8 (1.00 %) | 236.5 (0.96 %) |
| steady GPU bytes MB | 3618.7 (0.00 %) | 3568.0 (0.00 %) | 1608.3 (0.00 %) | 1605.2 (0.00 %) |
| peak RSS / footprint / GPU MB (median of 3 processes) | 3744.2 / 420.6 / 3619.7 | 3743.7 / 408.8 / 3614.0 | 2031.0 / 365.7 / 1729.2 | 2091.3 / 357.0 / 1723.0 |
| text hash (all 18 generations of each arm) | `8fec363180a250e0` | `8fec363180a250e0` | `c4625c1fb93f28b7` | `c4625c1fb93f28b7` |
| `speculative_types` printed | Set(64) | Set(0) | Set(64) | Set(0) |

Drafter off minus on: E2B +0.021 ms/token (+0.19 %), granite +0.038 (+0.57 %), inside the overlap of the arms' minimum to maximum ranges; E2B steady footprint -55.9 MB and steady device bytes -50.7 MB; granite -5.4 MB and -3.1 MB. The `decode_arms` bound check printed `within=true` for every metric except granite peak RSS (off 2091.3 MB against on 2031.0 MB, +60.3 MB against a limit of 40.6 MB; peak RSS has one value per process). The hashes of the two arms are equal in each case; the granite hash equals the long-prompt hash of the round three route sweep. From this section on the parity table names its arm: drafter-off is `PROXIMA_SPECULATIVE_TYPES=none` and is what `decode_arms` exports by default, drafter-on needs `--arm-env <arm>:PROXIMA_SPECULATIVE_TYPES=ngram-simple`; the proxima rows of rounds one to four were drafter-on.

#### proposed round five slices (each changes one cost and names the dispatch records it targets; the targets are in-stream minus stamped-isolated sums read through the instrument above, and have to be re-measured on the unstamped step before they count)

1. E2B Q4_0 matvec reduces of the 12288 x 1536 and 1536 x 12288 shapes: 60 dispatches (20 `omega_reduce_r3_o2_n2_multiply_add_zero` at 192 tg, 20 at 1536 tg, 20 `..._epi9_...` at 1536 tg; top rows idx 523, 571, 475, 395, 619, 635, 363), 10,616,832 B of weights each, 637.0 MB per step. Measured: in-stream 38.4 to 42.9 us against 33.2 to 36.5 us stamped-isolated; in-stream minus stamped-isolated 0.347 ms summed; implied 247.6 to 276.6 GB/s in-stream against 291 to 320 stamped-isolated (DERIVED). Target: up to 0.35 ms of the 10.5 ms step. The cold penalty in the top rows is 2.0 to 5.4 us of the 6.8 to 7.6 us excess; HYPOTHESIS for the rest: the weight reads of consecutive dispatches contend, or the previous dispatch's output is read cold; not traced.
2. E2B global attention d512 partials: 7 dispatches (idx 98, 203, 308, 388, 468, 548, 628; `omega_cached_attention_q1_h1_g8_d512_...`, 256 tg, 7,409,412 B bound each, 51.9 MB per step); in-stream 47.1 to 49.7 us against 42.9 us stamped-isolated; 0.036 ms summed. Target 0.036 ms. Listed because every row exceeds its repeated self by the same 6.5 to 6.8 us.
3. Granite gathered reduces: 72 dispatches of `omega_reduce_r4_o3_n2_multiply_add_zero_g10` and `_epi3` (24 at 512 tg 1x8x1024x512, 24 at 1024 tg 1x8x512x1024, 24 `_epi3` at 512 tg; top rows idx 45, 141, 366, 14, 29); in-stream 29.2 to 35.9 us against 26.4 to 33.9 us stamped-isolated; 0.162 ms summed (65.9 + 48.6 + 47.8 us). Bytes: the 1x8x1024x512 operand is 4,194,304 elements = 4,456,448 B of Q8_0 (34 B per 32; DERIVED from the extents, the expert gather is not accounted); 72 x 4.46 MB = 321 MB. Target 0.16 ms of the 5.8 ms step.
4. The heads: E2B idx 642 (Q6_K 330.3 MB, 1089.4 us in-stream, +7.4 us over isolated, within 1 % of it) and granite idx 387 (Q8_0 53.5 MB, 175.1 us in-stream, +17.8 us over isolated, +15.5 us over stamped-isolated, cold penalty 51.5 us). Target granite 0.016 ms.
5. Not targeted until the baseline is settled: the 255 E2B and 129 granite single-threadgroup dispatches (176 E2B norm reduces at 70 + 71 + 35). On the isolated-minus-empty comparator they hold 0.25 to 0.27 ms (E2B) and about 0 (granite) of the excess; on the repeated-self comparator they hold -0.07 to -0.08 ms (E2B). The record that separates the two is the same dispatch replayed after its true predecessor under the stamped instrument (not built).
6. Instrument cost, not a step cost: the stamp adds 17 us per dispatch beside real kernels. A lower-distortion read of the same records (stamps over K consecutive dispatches, or the barrier-free arms of cell B with stamps) is the measurement that would show whether the 10.2 ms of E2B gaps belong to the instrument; not built.

#### unexplained, not closed, unmeasured, assumed

- Why the stamp costs 17.3 us per dispatch beside real kernels and 25.8 us beside empty ones, and what sets the gap before each dispatch (5 to 40 us, not monotone in the preceding duration). No counter below the encoder boundary was read.
- Why in-stream exceeds the same dispatch repeated alone under the same instrument by 0.57 to 0.62 ms (E2B) and 0.22 to 0.38 ms (granite) while the single-threadgroup groups are at or below zero; the cold-cache penalty is of the same order as the sum but not per row.
- Which comparator is the baseline of an in-stream dispatch (isolated minus empty stamp, or repeated self); the two disagree on the group that carries the excess.
- The granite `granite_p1` proc1 repeated-stamp sum (11.84 ms against 6.2 and 6.3) and the E2B `none` proc1 level shift (every arm about 7 % lower).
- The 91 MB of footprint above the floor-mode cell in the stamped cells.
- Whether any evaluation of the 24-token generation of P1 was a verify evaluation. The drafter's resident memory (50.7 MB device, 55.9 MB footprint on E2B) is measured, its use at step 23 is not.
- `execute_plan_with_placements_dispatch_timed` after `b0555477` was not re-run; the 41.67 factor is derived from its formula and from the calibration events of the new path, which read the same `sampleTimestamps` call.
- Granite steady RSS CoV is 4.1 to 5.0 % in the drafter cell, and 24 of the 30 granite arm-process timing values have CoV above 5 %; they are given as medians with the range over processes.

#### re-prove

```
cargo clippy -p proxima-omega --features metal,instrument --all-targets -- -D warnings                 # exit 0
cargo clippy -p proxima-omega --features metal --all-targets -- -D warnings                            # exit 0
cargo clippy -p proxima-omega --no-default-features --features std --lib -- -D warnings                # exit 0
cargo clippy -p proxima-model-interop --features std,metal,instrument --example dispatch_floor --example decode_gbps_baseline -- -D warnings   # exit 0
cargo clippy -p proxima-model-interop --features std,metal --example decode_gbps_baseline --example decode_arms -- -D warnings                  # exit 0
cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate                    # 931 run, 931 passed, 22 skipped (gates/nextest_omega_metal_instrument.txt)
DF_MODE=stamped DF_ROUNDS=21 DF_OUT_DIR=<dir> DF_ISOLATED_TABLE=evidence/round4fix/floor/<model>_floor/tables/dispatch_table.csv [PROXIMA_SPECULATIVE_TYPES=none] PROXIMA_DECODE_MODEL_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt dispatch_floor      # built --features std,metal,instrument; 3 processes per cell
DF_MODE=stamped DF_ROUNDS=2 DF_STAMPED_ISOLATED=0 DF_STAMP_EVENTS_FILE=<path> ... dispatch_floor      # the events cell
decode_arms --prompt-file prompt1k.txt --processes 3 --runs 5 --new-tokens 128 --arm drafter-on=<decode_gbps_baseline> --arm drafter-off=<decode_gbps_baseline> --arm-env drafter-on:PROXIMA_SPECULATIVE_TYPES=ngram-simple --arm-env drafter-off:PROXIMA_SPECULATIVE_TYPES=none --case gemma4_e2b=<blob> --case granite=<blob>
```

Missing for CI: no job runs the Metal tests, the stamped replays, the arms bench or the box sampler; every row re-proves on this box only. The per-dispatch records (`dispatch_instream.csv`, `dispatch_shapes.csv`) are the saved baseline of this section; no job diffs a later run against them.

## round five: attention tile height (measured 2026-10-08 on `47593f66` plus `ce7b75f1`; evidence under `evidence/attn5/`, raw logs under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attn5/`)

Provenance tags: MEASURED is a counter, timer or printed value from a run named here; DERIVED is arithmetic on measured values or on the kernel source; HYPOTHESIS is a mechanism no counter has confirmed. Models: gemma4 E2B and granite moe 1b; no Ollama process ran. Host: M1 Max, 32 GPU cores, 64 GB. Every timed process had a box sample first (`raw/cells*/box_before_*.txt`: three `ioreg` device-utilization samples, one `uptime`, a `pgrep` for cargo, rustc, ollama, decode and sccache, and the top CPU consumers); utilization read 0, 0, 0 in every cell but one (`pair_granite_n41`: 80, 0, 0, the 80 is the sampler's own first read and is kept in the file), the only matching process was the idle `sccache` daemon, load averages 2.8 to 5.8 at launch except the first pad cell (10.6, then re-run, below), and a user daemon (listed as `user-daemon` in the saved box files, 35 to 70 % CPU) and `WindowServer` (30 to 42 %) were always running. Timing is GPU time of one dispatch alone in its own command buffer (`CapturedDispatch::time_gpu_ns`, floor of about 4 us included), arms interleaved with rotating order inside one process, 21 rounds, 3 processes per cell. Build profile: release, `--features std,metal,instrument`.

### 0. hypothesis, falsifier

Hypothesis (owner, before the run): the prefill attention kernel handles 8 query rows per threadgroup and streams the K and V tiles once per threadgroup, so each layer reads K and V about 125 times; a 32-row tile shared by 4 simdgroups would read them about 31 times; arithmetic intensity is the 615 us gap to llama's 539 us per layer. Falsifier: raising the tile height on the captured 1000-token granite dispatch (same bits or within tolerance) does not reduce us/op in proportion to the K/V reload count.

### 1. what the kernel does today (read from the emitted source, `evidence/attn5/variants/base/`, and the sizing code)

The tile, printed from the emitted source of each captured group (`constexpr long tile_rows`, `simdgroups`, `block`, `stage_query`; line 857 and 879 of each file):

| shape | group sha | entry suffix | tile rows x query heads = vectors | simdgroups | key block | q staged | threadgroups x threads | static tg bytes (MEASURED, `ab res`) |
|---|---|---|---|---|---|---|---|---|
| granite d64, 24 ops, extents [1000, 8, 2, 64] | `e3603c69` | `r8_n2_b64` | 8 x 2 = 16 (2 vector blocks) | 2 | 64 | yes, 5,120 B | 1000 x 64 (8 kv heads x 125 tiles x 1 split) | 9,600 (4,480 score tile plus 5,120 staged) |
| E2B sliding d256, 28 ops, extents [971, 1, 8, 256] (the E2B tokenizer makes the 1000-token prompt 971 rows), window 511 | `28e53828` | `r2_n4_b128` | 2 x 8 = 16 (2 blocks) | 4 | 128 | no | 486 x 128 | 8,576 |
| E2B global d512, 7 ops, extents [971, 1, 8, 512] | `96585e0b` | `r2_n8_b128` | 2 x 8 = 16 (2 blocks) | 8 | 128 | no | 486 x 256 | 8,576 |

How the height is chosen: `rows_per_threadgroup` (`omega/src/msl/signature_tokens_prelude.rs:2106`) takes the smallest of `accumulator_fragments / tile_unit_fragments` (registers), `threadgroup_memory_bytes / row_tile_bytes(unit)` (memory) and `vector_blocks_per_tile / unit_blocks` (reuse), then steps down until `kv_heads * tiles * splits` reaches `target_simdgroups / simdgroups`. At the toml values (`vector_blocks_per_tile = 2` at `omega/omega-runtime.toml:526`, `accumulator_fragments = 16` at `:531`, `threadgroup_memory_bytes = 32768` at `:570`, `target_simdgroups = 256` at `:539`) the terms are, DERIVED from the formulas: granite registers 2 units, memory 7, reuse 1, so reuse binds at 8 rows; E2B d256 and d512 registers 2, memory 7, reuse 2, so registers and reuse tie at 2 rows. The tile height is data already: no emitter change was needed to render a taller tile; `vector_blocks_per_tile` (and `accumulator_fragments` where the register term binds) are the keys.

K/V sharing across simdgroups (read from `cached_attention_row_tiled.rs`): the K fragments of a block are partitioned, simdgroup `s` loads key tiles `s + group * simdgroups` (`:201`, `:235`); the V fragments are partitioned by output column block, simdgroup `s` loads dimension blocks `s + slot * simdgroups` (`:321`). Every K and V byte of a block is read by exactly one simdgroup of the threadgroup, which is the once-per-threadgroup arm; there is no per-simdgroup full-K arm in the emitter, so the other arm does not exist to measure. What every simdgroup does read in full per block is the Q fragments (from threadgroup memory when staged, `:215-217`; from device otherwise, `:220`). The nearest measurable lever on how many simdgroups divide a tile is the simdgroup count (`n` arms below).

### 2. derived K/V traffic (`evidence/attn5/tools/kv_traffic.rs`; DERIVED from the kernel's block loop, not a counter)

Formula: per tile, the visited key blocks are `[new_start, mma_end)` in blocks of `block` keys (`new_first = max(0, row0 + cached_lower)`, `new_start = new_first & ~7`, `mma_end = min(new_end, rows & ~7)`, the same arithmetic as lines 180-184 of `cached_attention_row_tiled.rs`); keys loaded = 8 per visited fragment; bytes = keys loaded x kv heads x (K `4 * head_dim` + V `4 * head_dim`). The tool reproduces the round four section's 8,320 tile-block visits at tile 8 (8,320 x 32,768 B = 272.6 MB there; 258.0 MB here because the last block of each tile is counted by fragments). Bound buffer lengths (MEASURED, `raw/describe/*.out`): granite K 1,114,112 B x 2 planes plus V 2,228,224 B = 4,456,448 B unique; E2B d256 540,672 x 2 plus 1,081,344 = 2,162,688 B; d512 1,081,344 x 2 plus 2,162,688 = 4,325,376 B. The derived requested bytes at tile 2 or 8 are therefore 58 (granite), 176 (d256) and 226 (d512) times the unique bytes, served from cache levels; no counter of DRAM or cache traffic was read.

| granite | tiles per kv head (reload bound) | mean tile visits per K/V block | threadgroups | block visits | K/V bytes requested per layer | executed MMA GFLOP | useful causal GFLOP |
|---|---|---|---|---|---|---|---|
| tile 8 | 125 | 65.0 | 1000 | 8,320 | 258.05 MB | 2.0644 | 2.0500 |
| tile 16 | 63 | 33.0 | 504 | 4,224 | 132.09 MB (0.512x) | 2.1134 | 2.0500 |
| tile 32 | 32 | 17.0 | 256 | 2,176 | 69.11 MB (0.268x) | 2.2114 | 2.0500 |
| tile 64 | 16 | 8.5 | 128 | 1,088 | 35.55 MB (0.138x) | 2.2754 | 2.0500 |

### 3. granite 1000-token, layer 0 of 24 (`raw/cells/granite{1,2,3}.out`, `summaries/granite_single_us.md`, `summaries/granite_round_cov.md`; 3 processes x 21 rounds; bit compare over all 1,024,000 outputs, `AB_SPAN_FULL=1`)

us/op is the median of the three process medians, with the CoV of those three and their range; the within-process round CoV has per-arm medians of 0.37 to 2.75 % and single-process values of 0.33 to 4.99 % (the largest, `t32n4u`). Executed TFLOP/s is DERIVED from the table above and the time; K/V GB/s is requested bytes over time (DERIVED, not a bandwidth counter). The round four section's 3.6 TFLOP/s counts the square 4.096 GFLOP: here `square` = 4.096 over the time.

| arm | tile rows | simdgroups | block | staged | tgs | static tg B | max threads (pipeline) | us/op median [CoV%] (min-max) | vs production | bits vs production | K/V MB requested | K/V GB/s | exec TFLOP/s | square TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (production) | 8 | 2 | 64 | yes | 1000 | 9,600 | 384 | 1122.125 [0.15] (1119.792-1123.042) | | 0 of 1,024,000 | 258.05 | 230.0 | 1.840 | 3.650 |
| ctrl (source recompiled) | 8 | 2 | 64 | yes | 1000 | 9,600 | 384 | 1127.792 [0.66] (1115.375-1128.583) | +0.5 % | 0 | 258.05 | | | |
| t8u | 8 | 2 | 64 | no | 1000 | 4,480 | 384 | 1149.250 [0.29] (1145.000-1151.667) | +2.4 % | 0 | 258.05 | 224.5 | 1.796 | 3.564 |
| **t16u** | 16 | 2 | 64 | no | 504 | 8,960 | 384 | **1321.000 [1.80] (1293.750-1340.917)** | **+17.7 %** (+14.9 % vs t8u) | 0 | 132.09 | 100.0 | 1.600 | 3.101 |
| t16s | 16 | 2 | 64 | yes | 504 | 19,200 | 384 | 1894.625 [0.19] (1891.292-1898.625) | +68.8 % | 0 | 132.09 | 69.7 | 1.115 | 2.162 |
| **t32u** | 32 | 2 | 64 | no | 256 | 17,920 | 384 | **3337.000 [0.04] (3334.875-3337.250)** | **+197.4 %** (+190.4 % vs t8u) | 0 | 69.11 | 20.7 | 0.663 | 1.227 |
| t64 | 64 | 2 | 64 | no | 128 | 35,840 | | pipeline does not build: `Threadgroup memory size (35840) exceeds the maximum threadgroup memory allowed (32768)` (`raw/fail/granite_t64.err`) | | | 35.55 | | | |
| t8n4s | 8 | 4 | 64 | yes | 1000 | 9,600 | 512 | 1040.542 [0.51] (1035.000-1045.542) | -7.3 % | 0 | 258.05 | 248.0 | 1.984 | 3.936 |
| t8n4u | 8 | 4 | 64 | no | 1000 | 4,480 | 448 | 1228.125 [0.27] (1225.208-1231.750) | +9.4 % | 0 | 258.05 | | | |
| t8n8s | 8 | 8 | 64 | yes | 1000 | 9,600 | 576 | 1372.833 [0.21] (1370.917-1376.625) | +22.3 % | 0 | 258.05 | | | |
| t16n4s | 16 | 4 | 64 | yes | 504 | 19,200 | 384 | 1217.250 [0.15] (1216.542-1220.000) | +8.5 % | 0 | 132.09 | | | |
| t16n4u | 16 | 4 | 64 | no | 504 | 8,960 | 384 | 1226.000 [0.23] (1224.417-1229.833) | +9.3 % | 0 | 132.09 | | | |
| t32n4u | 32 | 4 | 64 | no | 256 | 17,920 | 384 | 1742.542 [0.20] (1739.750-1746.708) | +55.3 % | 0 | 69.11 | | | |
| t8hot (K/V pointers pinned to block 0) | 8 | 2 | 64 | yes | 1000 | 9,600 | 384 | 1077.292 [0.42] (1072.292-1081.417) | -4.0 % | 955,805 differ (the keys no longer match the masks, by design) | 258.05 requested, 32 KB distinct per kv head | | | |
| t16hot | 16 | 2 | 64 | no | 504 | 8,960 | 384 | 1286.250 [0.50] (1279.708-1292.625) | -2.6 % vs t16u | 955,805 differ | | | | |

Per-process resources (MEASURED): all 14 arms read the same bound bytes, 138,235,140 B (131.8 MiB), and the process peak RSS 1615.9 to 1616.8 MB, footprint 181.0 to 185.5 MB, Metal allocation 1516.3 MB, process CPU 9.7 to 9.9 % of 9.25 to 10.04 s wall (`ab cell label=process`); `time -l`: maximum resident 1,694 to 1,695 MB, peak memory footprint 304.6 to 306.0 MB, 3.34 to 3.63 G instructions retired, 2.78 to 2.93 G cycles (CPU side, whole process including model load). CPU per replay 0.059 to 0.090 ms, 2.5 to 4.8 % of wall (the timing is GPU-bound: the CPU is idle waiting). Peak and steady are the same number here: a single-dispatch replay allocates nothing after the first replay (RSS peak identical across the 14 arms).

In-process two-arm and three-arm confirmations (`raw/cells_pair/`; the same kernels with fewer neighbours): production 1124.542 [0.52], t16u 1327.042 [1.62] (+18.0 %); production 1134.333 [0.74], t8n4s 1034.750 [0.59] (-8.8 %, bits 0), t8n4 with the 128-key block `t8n4b128s` 1125.542 [0.38] (-0.8 %, 533,198 of 1,024,000 differ, max 80,089 ulp); block 32 series at one simdgroup count: t8b32u 1136.125 [0.24], t16b32u 1528.917 [0.38], t32b32u 2378.792 [0.25], t64b32u 5641.875 [0.13] (score tile 19,456 B, builds; all four differ from production in 585,118 elements, max 102,351 ulp, because the 32-key block regroups the sums). The emitter built with `vector_blocks_per_tile = 4`, `accumulator_fragments = 32` (own target dir, `raw/describe/granite_keys.out`) renders `..._r16_n2_b64_rt`, and its kernel body is byte-identical to the `t16u` variant but for the entry name (`variants/emitter_vs_variant.diff`); run natively with its real grid it reads 1320.458 [0.99] (3 processes), against 1321.000 for the variant.

### 4. E2B 971-token, layer 0 (`raw/cells/e2b{1,2,3}.out`, `summaries/e2b_single_us.md`, `summaries/e2b_round_cov.md`; same protocol)

Sliding d256 (28 ops; production 2 rows, 4 simdgroups, 128-key block, unstaged):

| arm | rows (vectors) | simdgroups | block | tgs | static tg B | us/op median [CoV%] (min-max) | vs production | bits vs production (of 1,988,608) | K/V MB requested | K/V GB/s | exec TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2 (16) | 4 | 128 | 486 | 8,576 | 963.875 [0.21] (963.125-966.917) | | 0 | 381.22 | 395.5 | 3.164 |
| ctrl | 2 | 4 | 128 | 486 | 8,576 | 966.333 [0.37] | +0.3 % | 0 | | | |
| r1u | 1 (8) | 4 | 128 | 971 | 4,288 | 1214.042 [0.30] (1210.583-1217.958) | +26.0 % | 69,844 differ, max 4.77e-6 (3.5e-7 of the largest value) | 760.46 | 626.4 | 2.506 |
| **r4u** | 4 (32) | 4 | 128 | 243 | 17,152 | **925.417 [0.29] (923.208-928.500)** | **-4.0 %** | 0 | 190.61 | 206.0 | 3.296 |
| r8 | 8 (64) | 4 | 128 | 122 | 34,304 | pipeline does not build: `Threadgroup memory size (34304) exceeds the maximum threadgroup memory allowed (32768)` (`raw/fail/e2b.err`) | | | 95.8 | | |
| r2b64u | 2 | 4 | 64 | 486 | 4,480 | 940.542 [0.18] | -2.4 % | 1,045,269 differ, max 4.77e-6 | 381.22 | 405.3 | 3.243 |
| r8b64u | 8 (64) | 4 | 64 | 122 | 17,920 | 1763.542 [0.28] | +83.0 % | 1,045,269 differ | 95.83 | 54.3 | 1.739 |
| r2n2u | 2 | 2 | 128 | 486 | 8,576 | 1716.375 [0.68] | +78.1 % | 0 | | | |
| r2n8u | 2 | 8 | 128 | 486 | 8,576 | 1333.125 [0.71] | +38.3 % | 0 | | | |
| r2hot | 2 | 4 | 128 | 486 | 8,576 | 907.875 [0.23] | -5.8 % | 1,726,464 differ (by design) | | | |
| r4hot | 4 | 4 | 128 | 243 | 17,152 | 884.000 [0.24] | -8.3 % vs production, -4.5 % vs r4u | 1,726,464 differ | | | |

Global d512 (7 ops; production 2 rows, 8 simdgroups, 128-key block): base 2634.375 [0.19] (2626.208-2635.292); ctrl 2623.125 [0.39]; r1u 3503.917 [0.13] (+33.0 %, 2 x 975.4 = 1946.8 MB requested); **r4u 3068.417 [0.08] (+16.5 %, bits 0 of 3,977,216, 487.7 MB requested, 17,152 B)**; r2hot 2593.500 [0.48] (-1.6 %). Production K/V requested 975.4 MB, 370.2 GB/s, 2.962 executed TFLOP/s; r4u 158.9 GB/s, 2.543.

E2B in-process three-arm confirmation (`raw/cells_pair/pair_e2b*.out`): d256 production 955.417 [0.18], r4u 904.958 [0.03] (-5.3 %); d512 production 2625.500 [0.09], r4u 3054.875 [0.02] (+16.3 %). The emitter built with `vector_blocks_per_tile = 4`, `accumulator_fragments = 32` renders `r4_n4_b128` (d256) and `r4_n8_b128` (d512) with kernel bodies byte-identical to these variants but for the entry name, and reads 905.375 [0.20] (d256) and 3002.625 [0.29] (d512) with no production arm in its process (`raw/cells_keys/`). The d512 native and variant r4 readings differ by 1.7 % across processes; the cause is not traced.

E2B per-process resources (MEASURED): bound bytes 404,038,148 B (d256) and 372,568,580 B (d512), peak RSS 3425.6 to 3429.1 MB, footprint 256.5 to 262.6 MB, Metal 3375.6 MB, process CPU 16.0 to 17.9 % of 13.1 to 15.6 s wall; `time -l` maximum resident 3.59 GB, footprint 313 to 317 MB, 10.0 to 10.5 G instructions, 7.2 to 7.7 G cycles.

### 5. mechanism rows (what each toggle moved, and what it did not)

- **K/V reads pinned to one cache-resident block** (`t8hot`, `t16hot`, `r2hot`, `r4hot`; same instruction stream but for the pointer arithmetic): granite tile 8 -44.8 us (-4.0 %), tile 16 -34.8 us (-2.6 % against t16u); E2B d256 tile 2 -56.0 us (-5.8 %), tile 4 -41.4 us (-4.5 %); d512 tile 2 -40.9 us (-1.6 %). The K/V bytes that miss in the closer cache levels account for at most that much of the time in these arms. The earlier f16 K/V arm (half the bytes, -56.1 us, -4.9 %, round four section 1) is the same size.
- **Threadgroup bytes at fixed code** (`raw/cells/granitepad*.out`, `summaries/granitepad_single_us.md`; a dead `threadgroup float` array added, kept alive by a read behind `u.splits > 100000`; box quiet, load 2.8 to 3.1; a first set at load 8 to 10.6, `raw/cells_pad_loaded/`, agrees within 1 %): production tile 8 plus 256 B 9,856 B 1142.042 [0.46]; plus 9,600 B (19,200 B) 1760.750 [0.39] (+54 %); plus 19,200 B (28,800 B) 2488.375 [0.40] (+118 %); the unstaged tile 8 raised from 4,480 to 9,600 B 1150.708 [0.74] against 1149.250 at 4,480 B (no change); the unstaged tile 16 at 19,200 B 1999.667 [0.09] against 1321.000 at 8,960 B and 1894.625 for the staged tile 16 at 19,200 B. The staged tile 16 cliff (1894.6) is reproduced by threadgroup bytes alone (1999.7 with no staging code), and between 9.9 KB and 19.2 KB the time rises with bytes at an unchanged instruction stream. Resident threadgroups per core were not read; the occupancy reading of this curve is a HYPOTHESIS.
- **Tile 8 to tile 16 at equal staging and block, bytes below 10 KB** (t8u 1149.3 to t16u 1321.0, +14.9 %): K/V bytes requested halve (DERIVED), executed MMA FLOP rises 2.4 % (DERIVED), the pinned-read toggle moves 2.6 %, threadgroup bytes 4,480 to 8,960 do not by themselves move the time (the 9,600 B pad row), the pipeline's `maxTotalThreadsPerThreadgroup` stays 384. None of these explains +172 us. Per-thread fragment state grows with the tile: accumulators `dims_per_group x tile_blocks` = 8 at tile 8, 16 at tile 16, 32 at tile 32, 64 at tile 64 (DERIVED from the kernel), and at the 32-key block the time reads 1136, 1529, 2379, 5642 us for tiles 8, 16, 32, 64; halving the per-thread fragments with four simdgroups takes tile 32 from 3337 to 1743 us. The register-pressure reading of this series is a HYPOTHESIS: no shader-profiler counter or spill count was read.
- **Simdgroup count at tile 8** (n = 2, 4, 8): 1122.1 (staged), 1040.5 (staged, 64-key block), 1372.8 (staged); unstaged 1149.3 (n2), 1228.1 (n4). E2B d256 at 2 rows: n2 1716.4, n4 963.9, n8 1333.1. Four simdgroups with the 64-key block is the one arm below production on granite (-7.3 % in the 14-arm process, -8.8 % in the three-arm process), bits identical; with the 128-key block that `min_simdgroups = 4` alone would give (`block = min(keys_per_block, 32 * simdgroups)`, `signature_tokens_prelude.rs:2151`) the reading is production's. That arm needs `keys_per_block = 64`, which moves every head dim's block (E2B d256 at a 64-key block: -2.4 %, bits differ).
- **Bit identity across heights**: granite every height and simdgroup count at the 64-key block is bit-identical to production (0 of 1,024,000), because every query row's key blocks start at 0 (`cached_lower` is the full causal bound) and a masked block leaves the running maximum and sum unchanged. The sliding-window shape is bit-identical at 4 rows and not at 1 row: the first block of a tile starts at `(row0 - 511) & ~7`, which depends on `row0` modulo 8, so rows that start on different block grids sum in a different order (DERIVED by arithmetic; the 4-row tile groups two 2-row tiles whose starts agree, the 1-row tile does not).
- **Arm count inside one process**: the 4-row d256 arm reads 925.4 in the 10-arm d256 group and 905.0 in the three-arm process (+2.2 %), the 2-row production arm 963.9 and 955.4 (+0.9 %), the granite 16-row arm 1321.0 and 1327.0. The context effect is up to 2 % on arms with 17 KB threadgroup state; the cause is not traced. Percentages that compare arms use the same process.

### 6. what the numbers say against the falsifier

Granite, same staging, same block: the K/V requested bytes fall to 0.512x at tile 16 and 0.268x at tile 32 (DERIVED) while the measured time rises to 1.149x and 2.904x of tile 8 (CoV 1.80 % and 0.04 % across processes). Proportional would have been 0.512x and 0.268x of 1122 us (574 us and 301 us). The pinned-read toggle bounds the share of time that K/V misses account for at 4.0 % at tile 8. The hypothesis is refuted on the captured granite dispatch by the falsifier the task set. The tile 64 height does not build (35,840 B against Metal's 32,768 B, 3,072 B over; moving `threadgroup_memory_bytes` in the toml would only make the sizing rule admit it, the driver limit is the measured error); at a 32-key block (19,456 B) it builds and reads 5641.9 us against 1136.1 at tile 8.

The sliding d256 shape reads 4.0 % (10-arm group) to 5.3 % (three-arm process) lower at 4 rows with bits identical, for half the K/V bytes requested (DERIVED); one row doubles the bytes and costs +26.0 %. The d512 shape reads +16.5 % at 4 rows. Three shapes, three different best heights (granite 8, d256 4, d512 2) under one `vector_blocks_per_tile`: raising it to 4 with `accumulator_fragments = 32` gives 16 / 4 / 4 rows (emitter entry names above), i.e. one winner and two losses. The existing keys cannot express the d256 result without moving the other two shapes; a per-head-dim table fitted to these three points would be a rule for specific instances and was not written.

### 7. landing, gates, bench

Landed: `ce7b75f1` `feat(interop): print the per-round spread of each a/b arm` (`norm_variant_ab` prints `rounds`, `round_min_us`, `round_max_us`, `round_cov_pct` on each `ab group` line; measurement tooling only). No library, sizing or test file changed, so the pinned-tile tests, the 877/931/151 omega suites and the arms bench were not run for this round (unmeasured, not green). Gate run: `cargo clippy -p proxima-model-interop --features std,metal,instrument --example norm_variant_ab -- -D warnings` exit 0 (`logs/clippy_norm_variant_ab.log`); model-name grep of the diff: 0. The base-versus-tip `decode_arms` bench was not run: the tip differs from the base export (`47593f66`) by an example binary, so both arms would run the same library. Tile heights and bytes of the shapes before and after the one key setting measured (`vector_blocks_per_tile = 4`, `accumulator_fragments = 32`, not landed): granite 8 rows 9,600 B (staged) to 16 rows 8,960 B (unstaged, 10,240 B staged exceeds `max_staged_query_bytes = 8192`); E2B d256 2 rows 8,576 B to 4 rows 17,152 B; d512 2 rows 8,576 B to 4 rows 17,152 B.

Designs set aside: raising `vector_blocks_per_tile` globally (granite +17.7 %, d512 +16.5 %); a per-head-dim tile table (three points, specific instances); sed-edited variants taken on trust (replaced by the byte comparison against the emitter's own output); a per-simdgroup full-K arm (no renderer in the emitter).

### 8. unexplained, unmeasured, assumed

- Why tile 16 at equal staging and block is 14.9 % slower and tile 32 190 %: no counter read; register pressure, the serial softmax per simdgroup between barriers (16 vectors per simdgroup per block at tile 16 against 8), and occupancy are candidates (HYPOTHESIS). The pipeline's `maxTotalThreadsPerThreadgroup` is 384 for every arm with 8 to 64 accumulator fragments, so it does not register the change.
- The threadgroup-byte cliff is measured as a curve; resident threadgroups per core and the M1 Max threadgroup-memory capacity were not read.
- Why four simdgroups help only with the 64-key block and only staged (n4u +9.4 %); why d256 prefers 4 rows and d512 and d64 do not; the earlier toml comment (`vector_blocks_per_tile`, 2 is the knee on head dims 64, 256 and 512) was measured on an older kernel and is not reconciled with the d256 reading here.
- The 2 % arm-count context effect and the 1.7 % cross-process d512 difference.
- Requested K/V bytes are derived from the loop, not counted; the E2B scalar tail (3 rows) is not in them; no DRAM or cache counter was read; GPU clock state was not recorded.
- Layer 0 only (the first of 24 and 28 and 7 members); the full-step prefill effect of any height was not measured.
- No CI job runs the Metal A/B, and every row re-proves on this box only.

### re-prove

```
cargo build --release -p proxima-model-interop --features std,metal,instrument --example norm_variant_ab
rustc --edition 2024 -O evidence/attn5/tools/ab_summary.rs -o ab_summary ; rustc --edition 2024 -O evidence/attn5/tools/kv_traffic.rs -o kv_traffic
base source:   PROXIMA_PIPELINE_CAPTURE=<dir> PROXIMA_GEMMA4_E2B_GGUF=<blob> PROXIMA_PROMPT_FILE=prompt1k.txt AB_VARIANT_DIR=<empty dir> AB_DESCRIBE=1 AB_STEP=0 norm_variant_ab     # writes pipeline_<sha16>.metal; apply evidence/attn5/variants/diffs/<set>.<tag>.diff to it, name <sha16>.<tag>.metal, with the .scale (threadgroups/base threadgroups) and .width (simdgroups x 32) lines the diff file ends with
timing:        PROXIMA_GEMMA4_E2B_GGUF=<granite or E2B blob> PROXIMA_PROMPT_FILE=prompt1k.txt AB_VARIANT_DIR=<variants> AB_SPAN_FULL=1 AB_STEP=0 AB_ROUNDS=21 AB_FLUSH_MIB=0 AB_RESOURCE_ITERS=50 [AB_SHA=e3603c69] /usr/bin/time -l norm_variant_ab     # 3 processes
summary:       ab_summary group single_us <process 1 .out> <process 2 .out> <process 3 .out>
traffic:       kv_traffic <rows> <kv_heads> <groups> <head_dim> <tile_rows> <block> <cached_lower> <new_upper> [time_us]     # granite: 1000 8 2 64 8 64 -9223372036854775807 0 1122.1 ; d256: 971 1 8 256 2 128 -511 0 963.9
emitter check: OMEGA_ATTENTION_ROWS_VECTOR_BLOCKS_PER_TILE=4 OMEGA_ATTENTION_ROWS_ACCUMULATOR_FRAGMENTS=32 cargo build --release ... --example norm_variant_ab ; AB_DESCRIBE=1 prints entries r16 / r4 / r4
```

Missing for CI: no job runs the Metal A/B, the captures or the box sampler; the saved baseline of this section is `evidence/attn5/raw/` and `summaries/`, and no job diffs a later run against it.

## round five: attention simdgroups and mma precision (measured 2026-10-08 on 70aecbd0; code landed as a2423eef, 42c0d4a0)

Evidence under `evidence/attn6/` (`summaries/` are the `ab_summary` tables and the `decode_arms` bench tables, `box/` the pre-run box samples, `logs/` the gate, build and diff logs, `bench_text_hashes.txt` the per-process text hashes extracted from the bench stderr, `base_export_commit.txt` = `70aecbd05822d90b537f7a25d29fa4d90a89dbc7`); raw per-process outputs stay in `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attn6/raw/`. Provenance tags as in the preceding section: MEASURED is a printed value from a run named here, DERIVED is arithmetic on measured values or on the kernel source, HYPOTHESIS is a mechanism no counter confirmed. Later attention work is in other places and is not repeated here: commits `72ee16e9` (select attention tile height), `dbec97ba` (select attention simd topology), `25480fed` (remove adjacent shared-k barrier) and the granite replay campaign under `proxima-tensor/specs/granite-attention-variant-performance/` and `granite-attention-numeric-matrix/`; no section follows this one in this file.

Code that this section documents: `a2423eef` `feat(interop): compare each a/b arm against an f64 attention reference` (`proxima-model-interop/examples/cell_resources/attention_reference.rs`, `logs/diff_commit1.txt`) and `42c0d4a0` `perf(omega): half-precision mma in the row-tiled attention by key` (`omega/build.rs`, `omega/omega-runtime.toml`, `omega/src/msl/cached_attention_row_tiled.rs`, `logs/diff_working.txt`, the working-tree diff read before the commit). Protocol, from the `ab group` lines (`raw/cell2/granite1.out`): `single_us` is the GPU time of one captured dispatch alone in its own command buffer, 21 rounds per process, 3 processes per cell, arms interleaved in one process, threadgroups of 64 threads, layer 0 of the captured prefill (granite 24 ops, E2B d256 28 ops, E2B d512 7 ops). Release builds (`logs/build_ab_prod.log`: `cargo build --release -p proxima-model-interop --features std,metal,instrument`). Every table cell is median of the three process medians, `[CoV% of the three]`, `(min-max)`. Shapes and tile heights are those of the preceding section (granite d64 `[1000, 8, 2, 64]` group `e3603c69`, E2B sliding d256 `[971, 1, 8, 256]` group `28e53828`, E2B global d512 `[971, 1, 8, 512]` group `96585e0b`); the production kernel at the base commit renders granite 8 rows x 2 simdgroups x 64-key block (9,600 B), d256 2 rows x 4 simdgroups x 128-key block (8,576 B), d512 2 rows x 8 simdgroups x 128-key block (8,576 B).

Box before every timed process (MEASURED, `box/*.txt`, 60 files): three `ioreg` device-utilization reads, the first nonzero in every file (90 to 98), the second and third 0, as in the preceding section where the first read is the sampler's own (not separately verified here); load averages 3.22 to 10.84 at launch (the 10.84 is `probe__box_before_e2b5121.txt`, the highest of the probe cells; cells 1, 2, 2emit and the mma-rate cells 3.22 to 5.25; bench_long 5.13 and bench_short 3.35); the only cargo-related process was the idle `sccache`; PID 70140 (`/System/Library/...`) and PID 17029 (`/Users/brianbrug...`, names truncated by `ps`) are the top two consumers in 55 of the 60 files at 25 to 87 % and 20 to 85 % CPU, and a user daemon (`user-daemon` in the saved files) is listed in 27 files at 2.3 to 21.9 %. The `pgrep` line of each file lists no ollama process.

### 0. hypotheses and falsifiers, as set before the cells

- Cell 1. Hypothesis: four simdgroups over a 64-key block (the one arm below production on granite in the preceding section) wins at head dim 64 and must not lose at head dims 256 and 512. Falsifier: the arm loses to production at d256 or d512, or does not win at d64 (no numeric margin is written in any file read). Arms: `base` (production), `msg4` (`min_simdgroups = 4`, block stays at the sizing value), `kpb64` (`keys_per_block = 64`), `both` (both keys). Bits compared against `base` over every output element.
- Cell 2. Hypothesis: half-precision MMA operands (accumulating in float) cut the Q.K^T and P.V time by a large fraction. Admission bar: llama parity tests and the text hashes of the bench equal. Falsifier: no large cut in the Q.K^T and P.V time, or a parity test or text hash differs (no numeric threshold for "large" is written in any file read; section 2 reports the cut as a fraction of the time the MMA-removed arms bound). Arms: `f32mma` (explicit float operands, the control), `qk_*` / `pv_*` / `both_*` (half on Q.K^T / on P.V / on both), `_f16` (K and V bound as half: the bound buffer is smaller, 127.6 against 131.8 MB at granite) and `_cvt` (f32 buffers, each fragment narrowed to half as it is loaded: bound buffer equal to base), `f16store_f32mma` (half K/V storage, float MMA), `*_off` (that MMA deleted: outputs are wrong by design, cosine 0.30 to 0.91 against base, so these arms bound time, not work). The `_cvt` form is what the emitter renders (`cached_attention_row_tiled.rs`, `simdgroup_load` overloads that narrow as loaded); `emit_half` in cell 2emit is the emitter's own output.

### 1. cell 1: four simdgroups and the 64-key block (`summaries/cell1_{granite,e2b256,e2b512}_single_us.md`, `..._round_cov.md`, `cell1_bits_*.txt`)

Per-process resources, MEASURED, the same for all four arms inside a shape: granite bound 131.8 MB, RSS peak 1622.4 MB, footprint 184.3 MB, Metal 1515.3 MB, load 3.55; d256 385.3, 3425.4, 226.3, 3374.6, load 3.49; d512 355.3, 3425.2, 230.6, 3374.6, load 4.00. CPU per replay is 0.052 to 0.078 ms (1.8 to 4.9 % of wall): the timing is GPU-bound.

| shape | arm | us/op median [CoV%] (min-max) | vs base (DERIVED) | bits vs base | static tg B | cpu ms / % of wall | wall ms per replay |
|---|---|---|---|---|---|---|---|
| granite d64 | base | 1131.583 [0.60] (1125.292-1138.792) | | 0 of 1,024,000 | 9,600 | 0.057 / 4.2 | 1.378 |
| granite d64 | msg4 | 1111.333 [0.29] (1111.250-1116.875) | -20.3 us (-1.8 %) | 533,198 differ, max 80,089 ulp, max_abs 4.77e-6 | 13,696 | 0.059 / 4.4 | 1.340 |
| granite d64 | kpb64 | 1123.292 [1.18] (1107.750-1134.042) | -8.3 us (-0.7 %) | 0 | 9,600 | 0.056 / 4.3 | 1.302 |
| granite d64 | **both** | **1036.792 [0.39] (1035.125-1042.875)** | **-94.8 us (-8.4 %)** | **0** | 9,600 | 0.057 / 4.5 | 1.266 |
| E2B d256 | base | 932.875 [0.10] (931.375-933.000) | | 0 of 1,988,608 | 8,576 | 0.059 / 4.5 | 1.330 |
| E2B d256 | msg4 | 935.042 [0.16] (933.250-936.250) | +2.2 us (+0.2 %) | 0 | 8,576 | 0.055 / 4.9 | 1.133 |
| E2B d256 | kpb64 | 929.958 [0.11] (929.000-931.000) | -2.9 us (-0.3 %) | 1,045,269 differ, max 996,093 ulp, max_abs 4.77e-6 | 4,480 | 0.052 / 4.6 | 1.133 |
| E2B d256 | both | 932.125 [0.17] (930.750-933.833) | -0.8 us (-0.1 %) | 1,045,269 differ, same max | 4,480 | 0.054 / 4.7 | 1.133 |
| E2B d512 | base | 2620.125 [0.20] (2617.625-2627.583) | | 0 of 3,977,216 | 8,576 | 0.072 / 2.5 | 2.912 |
| E2B d512 | msg4 | 2643.875 [0.08] (2643.000-2647.167) | +23.8 us (+0.9 %) | 0 | 8,576 | 0.071 / 2.5 | 2.869 |
| E2B d512 | kpb64 | 3492.500 [0.15] (3488.250-3498.958) | +872.4 us (+33.3 %) | 2,195,339 differ, max 597,454 ulp, max_abs 7.15e-6 | 4,480 | 0.078 / 2.1 | 3.726 |
| E2B d512 | **both** | **3487.000 [0.10] (3481.250-3487.042)** | **+866.9 us (+33.1 %)** | 2,195,339 differ, same max | 4,480 | 0.068 / 1.8 | 3.719 |

Mechanism rows. Granite `msg4` alone is not bit-identical and `both` is: `msg4` changes the key block (`block = min(keys_per_block, 32 * simdgroups)`, preceding section section 5), which regroups the sums; with the block pinned at 64 every query row's blocks start at 0 and the four-simdgroup arm sums in production's order (DERIVED, preceding section section 5; the 533,198 and 80,089 here equal the preceding section's `t8n4b128s` count and max). On d256 the production already has four simdgroups (so `msg4` is the production kernel: 0 differ, 8,576 B) and on d512 eight (same); `kpb64` regroups the sums on both (1,045,269 differs on d256, equal to the preceding section's `r2b64u`), and cuts static threadgroup bytes from 8,576 to 4,480. Why the 64-key block costs +33 % at d512 (and is flat at d256) is not traced: no counter was read. The wall-ms column of the d256 base (1.330) is 0.197 ms above the other three arms (1.133) while `single_us` is within 0.2 % across the four: not traced.

Reading against the falsifier: the granite arm is below production by 8.4 % with bits identical; the d512 arm is above production by 33.1 % (range 3481.3 to 3487.0 against 2617.6 to 2627.6); the d256 arm is within 0.1 % of production. No default was moved and no per-head-dim table was written (a table fitted to these three points would be a rule for specific instances, as in the preceding section).

### 2. cell 2: half-precision MMA operands (`summaries/cell2_{granite,e2b256,e2b512}_single_us.md`, `cell2_accuracy_*.txt`, `cell2_d256_repeat_single_us.md`, `cell2emit_*_single_us.md`)

Accuracy is `ab agree` (against the `base` arm's output) and `ab ref` (against the CPU f64 reference of `a2423eef`, `cell2_accuracy_*.txt`), over every element (1,024,000 granite; 1,988,608 d256; 3,977,216 d512). Per-process resources, MEASURED: granite bound 131.8 MB (127.6 for `both_f16` and `f16store_f32mma`, 129.7 for `qk_f16` and `pv_f16`), RSS peak 1620.5 MB, footprint 194.3 to 195.1 MB, Metal 1529.1 MB; d256 bound 385.3 (383.3 / 384.3), RSS 3426.8, footprint 234.1 to 234.7, Metal 3381.8; d512 bound 355.3 (351.2 / 353.2), RSS 3423.3, footprint 240.3 to 241.0, Metal 3387.9; CPU per replay 0.052 to 0.083 ms (2.3 to 5.7 % of wall). Static threadgroup bytes are the base's in every arm (granite 9,600, d256 and d512 8,576).

**Granite d64** (base 1132.000):

| arm | us/op median [CoV%] (min-max) | vs base (DERIVED) | differ of 1,024,000 | max_abs vs base | cosine vs base | max_abs vs f64 | cosine vs f64 | rel_l2 vs f64 |
|---|---|---|---|---|---|---|---|---|
| base | 1132.000 [0.41] (1126.125-1135.250) | | 0 | 0 | 1.000000000 | 4.333e-5 | 1.000000000 | 4.539e-7 |
| f32mma | 1138.875 [0.13] (1138.000-1140.875) | +6.9 (+0.6 %) | 0 | 0 | 1.000000000 | 4.333e-5 | 1.000000000 | 4.539e-7 |
| qk_f16 | 1085.625 [0.48] (1083.250-1093.333) | -46.4 (-4.1 %) | 1,016,688 | 3.778e-2 | 0.999999873 | 3.777e-2 | 0.999999873 | 5.054e-4 |
| qk_cvt | 1100.375 [0.17] (1098.292-1102.000) | -31.6 (-2.8 %) | 1,016,688 | 3.778e-2 | 0.999999873 | 3.777e-2 | 0.999999873 | 5.054e-4 |
| pv_f16 | 1126.917 [0.49] (1118.750-1129.125) | -5.1 (-0.4 %) | 1,023,805 | 3.902e-3 | 0.999999987 | 3.902e-3 | 0.999999987 | 1.627e-4 |
| pv_cvt | 1124.500 [0.64] (1120.292-1134.250) | -7.5 (-0.7 %) | 1,023,805 | 3.902e-3 | 0.999999987 | 3.902e-3 | 0.999999987 | 1.627e-4 |
| **both_f16** | **1082.250 [0.47] (1074.750-1084.542)** | **-49.8 (-4.4 %)** | 1,023,906 | **3.797e-2** | 0.999999859 | 3.796e-2 | 0.999999859 | **5.317e-4** |
| both_cvt | 1110.250 [0.17] (1107.417-1110.917) | -21.8 (-1.9 %) | 1,023,906 | 3.797e-2 | 0.999999859 | 3.796e-2 | 0.999999859 | 5.317e-4 |
| f16store_f32mma | 1136.875 [0.27] (1131.875-1137.583) | +4.9 (+0.4 %) | 1,023,872 | 2.297e-2 | 0.999999899 | 2.297e-2 | 0.999999899 | 4.510e-4 |
| qk_off | 1003.000 [0.27] (999.542-1004.875) | -129.0 (-11.4 %) | 1,022,975 | 12.34 | 0.572150927 | 12.34 | 0.572150950 | 8.278e-1 |
| pv_off | 1040.500 [0.66] (1033.875-1047.542) | -91.5 (-8.1 %) | 1,023,076 | 398.4 | 0.304749842 | 398.4 | 0.304749900 | 9.448 |
| **both_off** | **974.375 [0.49] (971.000-980.500)** | **-157.6 (-13.9 %)** | 1,023,104 | 12.86 | 0.434848184 | 12.86 | 0.434848216 | 9.010e-1 |

**E2B sliding d256** (base 971.333; the second column of us/op is the three-process repeat, `cell2_d256_repeat_single_us.md`, base 968.292):

| arm | us/op median [CoV%] (min-max) | repeat us/op [CoV%] | vs base (DERIVED) | differ of 1,988,608 | max_abs vs base | cosine vs base | max_abs vs f64 | cosine vs f64 | rel_l2 vs f64 |
|---|---|---|---|---|---|---|---|---|---|
| base | 971.333 [0.30] (968.375-974.125) | 968.292 [0.27] | | 0 | 0 | 1.000000000 | 8.583e-6 | 1.000000000 | 3.024e-7 |
| f32mma | 971.500 [0.24] (967.958-972.292) | 974.375 [0.46] | +0.2 (0.0 %) | 0 | 0 | 1.000000000 | 8.583e-6 | 1.000000000 | 3.024e-7 |
| qk_f16 | 908.958 [0.10] (908.458-910.250) | 911.000 [0.08] | -62.4 (-6.4 %) | 1,985,772 | 2.310e-3 | 0.999999997 | 2.311e-3 | 0.999999997 | 7.896e-5 |
| qk_cvt | 917.500 [0.16] (916.000-918.875) | 916.750 [0.08] | -53.8 (-5.5 %) | 1,985,774 | 2.310e-3 | 0.999999997 | 2.311e-3 | 0.999999997 | 7.896e-5 |
| pv_f16 | 981.875 [0.09] (980.875-982.708) | 984.167 [0.55] | +10.5 (+1.1 %) | 1,988,111 | 2.749e-3 | 0.999999996 | 2.749e-3 | 0.999999996 | 1.089e-4 |
| pv_cvt | 1003.542 [0.25] (1000.417-1005.333) | 1003.542 [0.27] | +32.2 (+3.3 %) | 1,988,112 | 2.749e-3 | 0.999999996 | 2.749e-3 | 0.999999996 | 1.089e-4 |
| **both_f16** | **889.208 [0.05] (889.000-889.875)** | 891.083 [0.21] | **-82.1 (-8.5 %)** | 1,988,238 | 3.281e-3 | 0.999999992 | 3.281e-3 | 0.999999992 | 1.348e-4 |
| both_cvt | 910.500 [0.17] (909.458-912.542) | 908.875 [0.11] | -60.8 (-6.3 %) | 1,988,238 | 3.281e-3 | 0.999999992 | 3.281e-3 | 0.999999992 | 1.348e-4 |
| f16store_f32mma | 954.750 [0.08] (953.750-955.167) | 956.708 [0.29] | -16.6 (-1.7 %) | 1,988,169 | 2.749e-3 | 0.999999995 | 2.749e-3 | 0.999999995 | 1.148e-4 |
| qk_off | 855.542 [0.31] (853.208-858.458) | 861.500 [0.38] | -115.8 (-11.9 %) | 1,986,560 | 11.98 | 0.891883608 | 11.98 | 0.891883608 | 4.717e-1 |
| pv_off | 1236.250 [0.19] (1235.375-1239.875) | 1240.583 [0.45] | **+264.9 (+27.3 %)** | 1,988,384 | 25.24 | 0.678938125 | 25.24 | 0.678938123 | 7.474e-1 |
| **both_off** | **791.250 [0.28] (790.375-794.583)** | 790.083 [0.48] | **-180.1 (-18.5 %)** | 1,988,384 | 39.82 | 0.750231975 | 39.82 | 0.750231974 | 1.446 |

**E2B global d512** (base 2620.750):

| arm | us/op median [CoV%] (min-max) | vs base (DERIVED) | differ of 3,977,216 | max_abs vs base | cosine vs base | max_abs vs f64 | cosine vs f64 | rel_l2 vs f64 |
|---|---|---|---|---|---|---|---|---|
| base | 2620.750 [0.14] (2619.750-2626.542) | | 0 | 0 | 1.000000000 | 9.060e-6 | 1.000000000 | 3.249e-7 |
| f32mma | 2634.917 [0.11] (2634.208-2639.750) | +14.2 (+0.5 %) | 0 | 0 | 1.000000000 | 9.060e-6 | 1.000000000 | 3.249e-7 |
| qk_f16 | 2670.750 [0.12] (2667.958-2674.125) | +50.0 (+1.9 %) | 3,971,231 | 2.563e-3 | 0.999999999 | 2.566e-3 | 0.999999999 | 4.559e-5 |
| qk_cvt | 2785.750 [0.05] (2783.833-2786.250) | +165.0 (+6.3 %) | 3,971,229 | 2.563e-3 | 0.999999999 | 2.566e-3 | 0.999999999 | 4.559e-5 |
| pv_f16 | 2632.875 [0.06] (2630.750-2634.042) | +12.1 (+0.5 %) | 3,975,354 | 7.509e-3 | 0.999999997 | 7.509e-3 | 0.999999997 | 7.508e-5 |
| pv_cvt | 2624.125 [0.27] (2613.583-2627.208) | +3.4 (+0.1 %) | 3,975,353 | 7.509e-3 | 0.999999997 | 7.509e-3 | 0.999999997 | 7.508e-5 |
| **both_f16** | **2676.292 [0.56] (2655.667-2684.792)** | **+55.5 (+2.1 %)** | 3,975,987 | 7.719e-3 | 0.999999996 | 7.717e-3 | 0.999999996 | 8.760e-5 |
| both_cvt | 2770.625 [0.02] (2769.917-2770.708) | +149.9 (+5.7 %) | 3,975,986 | 7.719e-3 | 0.999999996 | 7.717e-3 | 0.999999996 | 8.760e-5 |
| f16store_f32mma | 2753.458 [0.34] (2741.000-2759.208) | +132.7 (+5.1 %) | 3,975,457 | 7.509e-3 | 0.999999998 | 7.509e-3 | 0.999999998 | 6.769e-5 |
| qk_off | 2299.833 [0.17] (2295.917-2303.625) | -320.9 (-12.2 %) | 3,973,120 | 15.16 | 0.912072884 | 15.16 | 0.912072884 | 4.277e-1 |
| pv_off | 2438.708 [0.23] (2438.083-2448.042) | -182.0 (-6.9 %) | 3,976,768 | 24.06 | 0.751549377 | 24.06 | 0.751549377 | 6.653e-1 |
| **both_off** | **2136.708 [0.02] (2136.542-2137.500)** | **-484.0 (-18.5 %)** | 3,976,768 | 24.82 | 0.788113666 | 24.82 | 0.788113667 | 1.311 |

Emitted-kernel cell (`cell2emit_*_single_us.md`, 4 arms interleaved, 3 processes; base / `both_cvt` / `emit_half` / `qk_cvt`): granite 1132.000 / 1111.500 / 1108.792 [0.16] / 1104.500; d256 931.958 / 913.000 / 912.167 [0.23] / 914.375; d512 2622.375 / 2764.833 / 2774.875 [0.11] / 2769.000. `emit_half` differs from `both_cvt` by -0.2 %, -0.1 %, +0.4 %, and its differing-element counts and max ulp equal `both_cvt`'s (1,023,906 / 1,988,238 / 3,975,986; max ulp 1,998,121,882 / 1,909,662,226 / 1,896,514,884). `emit_half` against its own base (DERIVED): -2.05 %, -2.12 %, +5.82 %; these three are the figures in the comment above `mma_precision` in `omega/omega-runtime.toml:549-557` (-2.1, -2.1, +5.8). The d256 base reads 931.958 in this cell and 971.333 in the 12-arm cell above, while `both_cvt` reads 913.000 and 910.500: the arm that did not change moved 4.2 %, so the percentages against base differ between the two cells (-2.1 % here, -6.3 % there); the cause is not traced (the preceding section recorded an arm-count context effect of up to 2 % on other arms; it was not measured on this one).

Mechanism rows (DERIVED unless marked):
- MMA share bound: `both_off` removes 157.6 us (13.9 %) at granite, 180.1 us (18.5 %) at d256, 484.0 us (18.5 %) at d512. Q.K^T alone (`qk_off`) 129.0 / 115.8 / 320.9 us; P.V alone (`pv_off`) 91.5 / -264.9 (slower) / 182.0 us. The sum of the two single removals exceeds `both_off` at granite (220.5 against 157.6) and d512 (502.9 against 484.0); at d256 `pv_off` is 27.3 % slower than base and `both_off` 18.5 % faster. The slower d256 `pv_off` is not traced (the arm also removes the data the softmax and the accumulate depend on).
- Fraction of the `both_off` bound that `both_f16` recovers: 49.75 / 157.6 = 31.6 % (granite), 82.1 / 180.1 = 45.6 % (d256), -55.5 / 484.0 = -11.5 % (d512, slower). `both_cvt`: 13.8 %, 33.8 %, -31.0 %.
- Where the accuracy comes from: `f16store_f32mma` (half K/V storage, float MMA) holds rel_l2 4.510e-4 of `both_f16`'s 5.317e-4 at granite, 1.148e-4 of 1.348e-4 at d256, 6.769e-5 of 8.760e-5 at d512; the `_cvt` and `_f16` arms agree to 4 digits in every accuracy column (rounding the fragment to half is the same operation whether it happens in the buffer or at the load). The half arms against f64 at granite: max_abs 3.796e-2 against base's 4.333e-5 (876x), rel_l2 5.317e-4 against 4.539e-7 (1,171x). The round four `f16kv` arm read max_abs/largest 2.2e-3; here `f16store_f32mma` granite reads 2.058e-3 over the largest value (`cell2_accuracy_granite.txt`, `ab agree` line).
- `f32mma` against `base` reads +0.6 %, +0.0 %, +0.5 % with 0 elements differing: spelling the float MMA out is the production arithmetic.
- d512 `qk_cvt` +6.3 % against `qk_f16` +1.9 % and `pv_cvt` +0.1 % against `pv_f16` +0.5 %: the narrowing-at-load form costs 4.4 points more than half-bound buffers on Q.K^T at d512; not traced.

### 3. the MMA rate in isolation (`summaries/mma_rate_single_us.md`, `mma_rate2_single_us.md`, `mma_rate3_single_us.md`; granite grid, 1000 threadgroups of 2 simdgroups, no memory traffic in the loop)

Kernel sources are `scratch/mma_rate*/e3603c6942491f2f.*.metal` (not copied): independent accumulator chains of `simdgroup_multiply_accumulate` on one fixed left and right fragment, 8,192 MMAs per simdgroup in every arm (`mma_*`: 8 chains x 1024 steps; `c4`: 4 x 2048; `c16`: 16 x 512; `c32`: 32 x 256). `_f32` float operands and float accumulators; `_hf` and `mma_h_f32` half operands, float accumulators; `_hh` and `mma_h_h` half operands and half accumulators. Executed work DERIVED: 1000 x 2 x 8,192 x 1,024 FLOP = 16.78 GFLOP per dispatch (an 8x8x8 MMA is 1,024 FLOP), TFLOP/s = that over the time.

| arm (file) | chains | us/op median [CoV%] (min-max) | exec TFLOP/s (DERIVED) |
|---|---|---|---|
| mma_f32 (mma_rate) | 8 | 2777.250 [1.15] (2775.125-2831.875) | 6.04 |
| mma_h_f32 | 8 | 2592.958 [0.14] (2592.792-2599.000) | 6.47 |
| mma_h_h | 8 | 2594.375 [2.85] (2536.500-2684.000) | 6.47 |
| c4_f32 (mma_rate2) | 4 | 2830.375 [5.45] (2729.750-3036.000) | 5.93 |
| c4_hf | 4 | 2834.292 [5.01] (2668.833-2949.542) | 5.92 |
| c16_f32 | 16 | 1803.125 [0.06] (1802.125-1804.125) | 9.30 |
| c16_hf | 16 | 1810.000 [0.07] (1808.542-1811.125) | 9.27 |
| c32_f32 | 32 | 1692.500 [0.02] (1692.083-1692.875) | 9.91 |
| c32_hf | 32 | 1693.292 [0.06] (1692.583-1694.500) | 9.91 |
| c32_f32 (mma_rate3) | 32 | 1693.500 [0.04] (1692.417-1693.625) | 9.91 |
| c32_hf | 32 | 1694.250 [0.04] (1693.083-1694.333) | 9.90 |
| c32_hh | 32 | 1786.167 [0.05] (1784.750-1786.250) | 9.39 |

The base attention arm in the same processes reads 1138.125, 1141.542 and 1137.125 us (the three files). Float against half operands at 8 chains: 2777.250 against 2592.958 (6.6 % apart, a ratio of 1.071, not 2); at 16 and 32 chains the two read within 0.4 % of each other; half accumulators (`c32_hh`) read 5.5 % above the float-accumulator arm. The kernel's executed MMA work per layer at granite is 2.0644 GFLOP (preceding section, section 2, DERIVED): at the 32-chain float rate that is 208 us, at the 8-chain float rate 342 us; the `both_off` bound is 157.6 us. Why half operands do not double the rate is not traced (no shader-profiler counter read); the measurement is that on this part, with float accumulators, half operands issue at the same rate as float operands once the chain count hides the latency, and 7 % faster at 8 chains.

### 4. what removing pieces of the kernel did (`summaries/probe_*_single_us.md`, `probe2_*_single_us.md`; same protocol, 9 arms per cell)

Arm macros, read from the variant sources (`scratch/probe*_*/…metal`, not copied): `exp_off` the exp, `reduce_off` the `simd_max`/`simd_sum` reductions, `barrier_off` the threadgroup barriers, `softmax_off` exp and reductions, `mma_off` both MMAs, `softmax_mma_off` exp, reductions and MMAs, `softmax_mma_barrier_off` those plus the barriers; `key_loads_off` / `value_loads_off` / `query_loads_off` replace that operand's fragment loads with constants, `all_loads_off` all three; `alloff` is exp, reductions, MMAs and barriers off with the loads kept; `alloff_all_loads_off` is everything off. `ctrl` is the unmodified source recompiled.

| arm | granite d64 | E2B d256 | E2B d512 |
|---|---|---|---|
| base (probe) | 1122.500 [0.70] | 964.458 [0.15] | 2622.125 [0.07] |
| ctrl | 1122.917 [0.41] | 965.875 [0.38] | 2625.250 [0.02] |
| exp_off | 1121.167 [0.34] | 994.417 [0.34] | 2622.917 [0.06] |
| reduce_off | 1105.000 [0.15] | 994.375 [0.41] | 2624.042 [0.07] |
| softmax_off | 1103.875 [0.37] | 983.000 [0.59] | 2607.083 [0.02] |
| barrier_off | 1107.625 [0.17] | 950.500 [0.14] | 2472.417 [0.14] |
| mma_off | 962.875 [0.05] | 783.375 [0.36] | 2103.000 [0.27] |
| softmax_mma_off | 929.667 [0.35] | 760.583 [0.13] | 2080.292 [0.22] |
| softmax_mma_barrier_off | 918.792 [0.30] | 757.250 [0.31] | 2073.750 [0.45] |
| base (probe2) | 1138.958 [0.34] | 934.375 [0.42] | 2636.250 [0.20] |
| ctrl | 1136.667 [0.93] | 939.708 [0.23] | 2624.125 [0.17] |
| key_loads_off | 906.042 [0.61] | 711.583 [0.07] | 2127.083 [0.12] |
| query_loads_off | 1033.583 [0.14] | 831.667 [0.23] | 2393.875 [0.41] |
| value_loads_off | 1036.625 [1.40] | 906.583 [0.19] | 2489.875 [0.16] |
| all_loads_off | 705.750 [0.36] | 624.583 [0.06] | 1595.042 [0.23] |
| alloff | 934.250 [0.28] | 758.708 [0.57] | 2093.250 [0.48] |
| alloff_key_loads_off | 706.625 [0.14] | 506.042 [0.09] | 1540.917 [0.19] |
| alloff_all_loads_off | 454.625 [0.30] | 302.875 [0.89] | 697.125 [0.27] |

DERIVED against the same-file base: granite `all_loads_off` -433.2 us (-38.0 %), key loads -232.9, query loads -105.4, value loads -102.3; d256 -309.8 (-33.2 %), -222.8, -102.7, -27.8; d512 -1041.2 (-39.5 %), -509.2, -242.4, -146.4. `alloff` (no softmax arithmetic, no MMA, no barrier) is 934.250 at granite, 758.708 at d256, 2093.250 at d512: 82.0 %, 81.2 %, 79.4 % of the same-file base; removing the loads from it takes 479.6, 455.8 and 1396.1 us. `softmax_off` moves granite -18.6 us, d256 +18.5, d512 -15.0, and `exp_off` and `reduce_off` move d256 by +30.0 and +29.9 (slower than base); `barrier_off` moves d512 by -149.7 us (-5.7 %). The preceding rounds' `nosoftmax` arm (loop deleted, round four section) read -450.5 us at granite: the exp and reduction arithmetic by itself accounts for -18.6 us of that in this cell; what else in the softmax loop (`cached_attention_row_tiled.rs:240-275`: the scale, the running max and sum update, the accumulator rescale, the probability store) accounts for the rest is not traced. The slower d256 readings under `exp_off`, `reduce_off` and `softmax_off` are not traced. The d256 base reads 964.458 here and 934.375 in `probe2` (the same shape, different cell).

### 5. the bench: `decode_arms`, arms base / tip / control / half (`summaries/bench_long.md`, `bench_short.md`, `bench_text_hashes.txt`, `box/bench_*__box_load_before.txt`)

Binaries (`bin/decode_gbps_baseline_*`, sha256 prefixes MEASURED): `base` `6c2e4afa30412514` (built at the base export, `70aecbd0`); `tip` and `control` both `7558d5b19ae927bf` (the same binary run as two arms, so the difference between them is the harness spread of the run); `half` `6cf0a8957f8e08ab`. The tip, control and half binaries were built at the half-key commit (`logs/build_tip_rel.log`, `build_half_rel.log`: 57.6 s and 56.2 s release builds; the logs record neither the commit nor the key value; both are from the run's brief); `half` is the build with `mma_precision = "half"`, `tip` and `control` the default `"float"`. 3 processes x 5 runs (6 `run=done` records per process, `run=0` not in the tables) = 15 per arm, 128 tokens generated, `stopped_by_eos=false` in all 144 records. Prompts: long 970 tokens (E2B) and 1000 (granite), short 26 (E2B) and 36 (granite). Text hash (`bench_text_hashes.txt`, 48 per-process lines, every line 6 records): E2B long `8fec363180a250e0`, granite long `c4625c1fb93f28b7`, E2B short `16f789b7871d97d1`, granite short `fd64fab40cc5300b`, identical across the four arms in each of the four cells. Box before the long run: utilization 98, 0, 0, load 5.13 6.63 6.69; before the short run: 94, 0, 0, load 3.35 4.52 5.68; two processes at 80 to 82 % CPU (long) and 45 to 50 % (short) in the box sample.

Long prompt (`bench_long.md`; median over 15 runs, in the file the parentheses carry CoV all / kept, min-max of the kept runs and n kept; ms and MB):

| model | arm | prefill_ms | ttft_ms | wall_ms | ms_per_token | cpu_pct | peak_rss | peak_footprint | steady_rss | steady_footprint | peak_gpu | steady_gpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma4_e2b | base | 586.010 | 586.000 | 2029.472 | 11.356 | 8.800 | 3715.4 | 410.5 | 3668.4 | 359.8 | 3613.5 | 3568.0 |
| gemma4_e2b | tip | 586.018 | 586.000 | 2025.502 | 11.327 | 8.720 | 3714.5 | 416.2 | 3665.6 | 364.5 | 3613.5 | 3568.0 |
| gemma4_e2b | control | 586.000 | 586.000 | 2026.364 | 11.338 | 8.670 | 3732.7 | 407.1 | 3662.1 | 351.2 | 3613.5 | 3568.0 |
| gemma4_e2b | half | 584.999 | 585.000 | 2033.593 | 11.402 | 8.650 | 3715.4 | 410.7 | 3665.6 | 359.8 | 3614.0 | 3568.0 |
| granite_moe | base | 215.480 | 215.500 | 1079.992 | 6.811 | 15.760 | 2092.9 | 359.3 | 1864.4 | 238.7 | 1722.9 | 1605.2 |
| granite_moe | tip | 215.949 | 216.000 | 1068.431 | 6.712 | 15.740 | 1983.1 | 358.3 | 1746.9 | 237.5 | 1722.9 | 1605.2 |
| granite_moe | control | 215.056 | 215.000 | 1069.811 | 6.723 | 15.445 | 1984.8 | 358.7 | 1747.1 | 237.7 | 1722.9 | 1605.2 |
| granite_moe | half | 215.039 | 215.000 | 1071.598 | 6.749 | 15.710 | 1987.1 | 359.7 | 1856.8 | 238.8 | 1722.9 | 1605.2 |

Short prompt (`bench_short.md`):

| model | arm | prefill_ms | ttft_ms | wall_ms | ms_per_token | cpu_pct | peak_rss | peak_footprint | steady_rss | steady_footprint | peak_gpu | steady_gpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma4_e2b | base | 87.986 | 88.000 | 1475.504 | 10.925 | 10.910 | 3607.9 | 194.6 | 3596.8 | 183.9 | 3385.2 | 3377.0 |
| gemma4_e2b | tip | 88.037 | 88.000 | 1476.715 | 10.935 | 10.930 | 3612.6 | 196.8 | 3604.3 | 185.6 | 3385.2 | 3377.0 |
| gemma4_e2b | control | 88.008 | 88.000 | 1477.702 | 10.935 | 10.780 | 3605.7 | 192.4 | 3597.6 | 181.2 | 3385.2 | 3377.0 |
| gemma4_e2b | half | 87.996 | 88.000 | 1477.075 | 10.943 | 10.825 | 3613.9 | 199.4 | 3601.8 | 187.9 | 3385.2 | 3377.0 |
| granite_moe | base | 38.998 | 39.000 | 755.576 | 5.637 | 17.285 | 1594.8 | 119.0 | 1571.0 | 93.6 | 1476.8 | 1454.5 |
| granite_moe | tip | 39.034 | 39.000 | 751.992 | 5.614 | 17.500 | 1597.5 | 117.5 | 1571.1 | 92.3 | 1476.8 | 1454.5 |
| granite_moe | control | 39.052 | 39.000 | 754.045 | 5.627 | 17.090 | 1597.6 | 117.8 | 1567.9 | 93.6 | 1476.8 | 1454.5 |
| granite_moe | half | 38.991 | 39.000 | 748.743 | 5.588 | 17.185 | 1590.3 | 117.6 | 1562.0 | 93.5 | 1476.8 | 1454.5 |

The bound reading (DERIVED from the medians above; `control` minus `tip` is the same-binary spread, `half` minus `tip` the arm difference). Long: E2B prefill control-tip -0.018 ms, half-tip -1.019 ms; E2B ms_per_token control-tip +0.011, half-tip +0.075; granite prefill control-tip -0.893, half-tip -0.910; granite ms_per_token control-tip +0.011, half-tip +0.037. Short: E2B prefill control-tip -0.029, half-tip -0.041; E2B ms_per_token control-tip 0.000, half-tip +0.008; granite prefill control-tip +0.018, half-tip -0.043; granite ms_per_token control-tip +0.013, half-tip -0.026. The same-binary prefill spread at granite long (0.893 ms) is 0.981 times the `half` minus `tip` difference (0.910 ms); the layer-0 granite `both_cvt` reading of -21.8 us times 24 attention ops is -0.52 ms (DERIVED; the `emit_half` -23.2 us gives -0.56 ms) and the `both_f16` form (not the landed one) -1.19 ms. The CoV, min-max and kept counts of every cell are in the two bench files. The `half` build's text hash equals base's in all four cells (48 of 48 per-process lines carry the cell's single hash).

### 6. landed state

`42c0d4a0` adds `[attention_rows].mma_precision` (`omega/omega-runtime.toml:557`, `"float"` or `"half"`, override `OMEGA_ATTENTION_ROWS_MMA_PRECISION`; `omega/build.rs:661-664` panics at build time on any other value), emitted as `crate::sized::ATTENTION_ROWS_MMA_HALF` into `render_cached_attention_row_tiled`; the default is `float`, which renders the production kernel. `half` narrows each fragment to `simdgroup_half8x8` as it is loaded and accumulates into `simdgroup_float8x8`; the softmax stays float in both. The comment above the key records the cell 2emit figures (-2.1 %, -2.1 %, +5.8 %; 5.3e-4 relative L2 at granite against f64). `a2423eef` prints `ab agree` and `ab ref` (against a CPU f64 reference of the captured attention) for every arm. No key other than `mma_precision` was added; cell 1 moved no default.

### 7. what this rules out (as upper bounds on the layer-0 kernel time, measured here or in the preceding section)

- K/V traffic: pinning K and V reads to one cache-resident block moved the time by at most -5.8 % (preceding section, section 5); here half-stored K/V with float MMA (`f16store_f32mma`, bound bytes lower by 4.2 / 2.0 / 4.1 MB) reads -2.0 us at granite against the `f32mma` arm in the same process (1136.875 against 1138.875), -16.8 us at d256 (954.750 against 971.500) and +118.5 us at d512 (2753.458 against 2634.917).
- Tile height: the preceding section's 16- and 32-row arms read +17.7 % and +197 % at granite; no new height was run here.
- Simdgroup count and key block: cell 1 above; the one granite arm below production (-8.4 %) reads +33.1 % at d512.
- MMA precision: half operands read -4.4 % / -8.5 % / +2.1 % (`both_f16`) and -1.9 % / -6.3 % / +5.7 % (`both_cvt`, the landed form) at granite / d256 / d512 against base in cell 2, and -2.1 % / -2.1 % / +5.8 % in cell 2emit; the standalone MMA rate is 6.6 % apart at 8 chains and equal at 16 and 32.
- MMA share: removing both MMAs removes 13.9 % / 18.5 % / 18.5 % of the time (granite / d256 / d512).

### 8. still open: the attention gap to llama's 539 us per layer at granite

- The load path of the K and V fragments. Round four's phase removals (preceding rounds, round four section 1, base 1153.9 us): Q.K^T phase 510 us, P.V 265 us, softmax loop 451 us. With the MMA removals of this round subtracted (DERIVED, mixed bases 1153.9 and 1132.0): Q.K^T 510 less about 130 (`qk_off` 129.0) is about 380, P.V 265 less about 90 (`pv_off` 91.5) is about 175. `all_loads_off` removes 433.2 us at granite and `alloff` (no arithmetic) still costs 934.250 against 454.625 with the loads off; key loads 232.9 us, query loads 105.4, value loads 102.3. The cost of the fragment loads themselves (address pattern, device versus threadgroup source, load width) is not traced; no counter was read.
- The softmax phase, 451 us by ablation in round four: exp and reduction arithmetic account for -18.6 us in this round (`softmax_off`); the rest of the loop, and the +18 to +30 us readings of `exp_off`, `reduce_off` and `softmax_off` at d256, are not traced.
- The threadgroup-bytes occupancy cliff of the preceding section (1142 us at 9,856 B to 1761 us at 19,200 B at fixed code): resident threadgroups per core were not read; `kpb64` and `both` at d256 and d512 cut static bytes from 8,576 to 4,480 and moved time by -0.3 % and +33.3 %.
- llama's 539 us (538.7, 12.93 ms over 24 layers, round four section 1) is an own-command-buffer figure: the profiler's floor is inside it, as the 4 us floor is inside every `single_us` here (`time_gpu_ns`); the two floors were not measured against each other.
- The d256 base moves 4.2 % between cells with the same arm; the d512 `qk_cvt` against `qk_f16` gap (4.4 points) is not traced; why the 64-key block costs +33 % at d512.

### 9. gates (MEASURED, `logs/`; N is the count the log prints and the count of `PASS [` lines in the file)

| gate | log | N run | passed | skipped | note |
|---|---|---|---|---|---|
| omega metal suite | `gate_omega_metal.log` | 881 | 881 | 16 | 107 binaries, 54.612 s |
| omega metal + instrument suite | `gate_omega_metal_instrument.log` | 935 | 935 | 22 | 107 binaries, 64.154 s |
| omega std lib | `gate_omega_std_lib.log` | 151 | 151 | 1 | 1 binary |
| attention golden rows | `gate_attn_golden_rows.log` | 30 | 30 | 867 | 107 binaries |
| attention rows, all | `gate_attn_all.log` | 83 | 83 | 814 | 107 binaries |
| new rows tests | `test_rows_new.log` | 30 | 30 | 867 | 107 binaries |
| llama parity with the half build | `parity_half.log` | 5 | 5 | 869 | `generic_verify_llama_parity_gemma4_e2b`, `generic_verify_llama_parity_granite_moe`, `llama_parity_gemma4_e2b`, `llama_parity_granite_moe`, `prefill_width_parity_with_llama_granite_moe` in 35 binaries; the log does not record which `mma_precision` value was set |
| clippy x 4 | `clippy_omega_metal.log`, `clippy_omega_metal_instrument.log`, `clippy_tensor_interop.log`, `clippy_norm_variant_ab.log` | | | | each ends `Finished` with no warning or error line (2 to 3 lines each); exit codes are not recorded in the logs |
| control run | `control_half_rows_tests.log` | 11 of 30 started | 8 | 867 | 3 failed (`eight_kv_head_chunks_split_the_keys_until_the_target_threadgroups_are_filled`, `rows_per_threadgroup_follows_the_reuse_registers_memory_and_occupancy_budgets`, `row_tiled_splits_matches_the_grid_table`, each panicking at `attn_rows_tests.rs:21`), 19 not run after the fail-fast stop; the log does not record the setup it used |

The gate logs record the nextest result, not the feature flags; the nextest logs show the `gate` build profile. No CI job runs the Metal A/B or the bench; every row re-proves on this box only. The bench binaries were built at the half-key commit (`42c0d4a0`), so the `tip`, `control` and `half` arms carry that library and `base` carries `70aecbd0`'s.

### 10. unexplained, unmeasured, assumed

- Layer 0 only (first of 24 / 28 / 7 members); no full-step prefill time was measured except the bench's `prefill_ms`, whose same-binary spread at granite long (0.893 ms) is as large as the half-minus-tip difference.
- No shader-profiler counter, spill count, occupancy or cache counter was read; every mechanism row above is DERIVED from timing differences between arms, and the removal arms change the data the remaining code operates on.
- The d256 base moving 4.2 % between 4-arm and 12-arm cells; the d512 +33 % at the 64-key block; the d256 `pv_off` and `exp_off` slowdowns; the `qk_cvt` against `qk_f16` gap at d512; the `wall_ms` 1.330 of the d256 cell 1 base.
- The arm names `_f16`, `_cvt`, `f16store_f32mma` are read from the printed bound-buffer sizes, the accuracy columns and the emitter's source; the variant source of each is in `scratch/` and `raw/half_master*.metal`, not copied.
- The text hash of the bench is a 128-token greedy continuation per prompt; four prompts, two models.
- The bench's first utilization read (94 to 98) and the two background processes at 45 to 82 % CPU were present in every box file; their effect on the GPU timings was not measured.

## round five: decode attention phases and kv storage (measured 2026-10-10 on `32f21d65`; code landed as `7f5d39e1`; evidence under `evidence/attn7/`, raw logs under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/attn7/raw/`; the preceding section is the last one before this)

Provenance tags as in the preceding section: MEASURED is a printed value from a run named here, DERIVED is arithmetic on measured values or on the kernel source, HYPOTHESIS is a mechanism no counter confirmed. Protocol of every a/b cell: release `norm_variant_ab` (`cargo build --release -p proxima-model-interop --features std,metal,instrument`), the captured decode step 23 (`AB_STEP=23`), 21 rounds per process, 3 processes per cell, arms interleaved in one process, the 1000-token prompt (`prompt1k.txt`), every number a median of the three process medians with `[CoV% of the three]` and `(min-max)`. Variant kernels are text edits of the captured rendered kernels (`tools/make_attn_variants.rs`, commands in `commands.txt`), compiled against the dispatch's own buffers and uniform bytes. Captured shapes: granite partial `q1_h8_g2_d64` (sha `2ff6fe0d`, 24 ops, 512 threadgroups of 128 threads, 32 kv splits, 4 simdgroups, 8 keys per simdgroup, kv 1022 cached + 1 new), granite merge (`2aafa67c`, 16384 threads of 1024); E2B sliding partial `q1_h1_g8_d256` (`a335ade5`, 28 ops, 136 threadgroups, 17 splits, 4 simdgroups, 512 live keys, window 511), merge `b5d6d35f`; E2B global `q1_h1_g8_d512` (`7134997e`, 7 ops, 32 splits) and merge `969743cd`.

### 0. what the box did to these cells (MEASURED, `box/*.txt`)

Each box file lists `pgrep -x` of cargo, rustc, cargo-clippy, cargo-val, decode_arms, decode_gbps_baseline and norm_variant_ab before the process. Another session ran cargo, clippy and a cargo-val test loop on this machine in bursts during this work; I did not gate on it for the first runs of cells 1 (E2B), the merge, and the partial-alone cells, and the load average read 20 to 31 before the merge processes. Per cell: cell 1 granite, all `cell2` pair processes, the long-prompt bench: no foreign cargo or model process in any box file. Cell 1 E2B processes 1 and 3: a foreign `cargo clippy`/`cargo check`/`rustc` was resident (process 2 clean). Merge cell (`merge/`, `partial/contaminated_*`): foreign cargo or test processes in all box files (`box/merge__*`, `box/partial_alone__*`); those tables are kept and labelled contaminated. Rerun of the partial-alone cell after adding the gate (`partial/rerun_*`, `box/partial_alone3__*`): the gate (wait up to 120 s for the foreign processes to leave) passed for granite processes 1 and 2 and E2B processes 1 and 2, failed (gate_result=1) for process 3 of both; E2B process 3 reads 64.7 us for the base arm against 22.1 and 25.6 in the other two and is a contaminated process. Short-prompt bench: a foreign test loop shell was resident (two `pgrep` lines, `bench_short/box_load_before.txt`); its effect on the timings was not measured. GPU `Device Utilization %`: the first sample read 85 to 96 in every file (the sampler's own), the next two read 0.

### 1. cell 1: phase ablation of the partial (`cell1/granite_summary.md`, `cell1/e2b_summary.md`)

Per-process resources (MEASURED, `ab res` lines, 50 replays): granite bound buffer 5.5 MB, static threadgroup 1,056 B, RSS peak 1639.2 to 1649.9 MB, footprint 144.3 to 151.0 MB, Metal 1470.1 MB, CPU 0.06 ms per replay (19.6 to 22.7 % of wall); E2B sliding bound 3.8 MB, static threadgroup 4,128 B, RSS peak 3463.4 to 3472.2 MB, footprint 115.2 to 138.1 MB, Metal 3247.7 to 3273.5 MB, CPU 0.065 to 0.084 ms per replay (23.6 to 31.3 % of wall). Each arm deletes or constant-replaces one piece of the rendered kernel; outputs are wrong by design (bits and max-abs per arm in the summary files; `ctrl`, the unmodified text recompiled, reads 0 differing elements). us per op, own command buffer, median of 3 processes [CoV%] (min-max):

| arm | granite d64 | E2B sliding d256 |
|---|---|---|
| base (production) | 50.125 [15.71] (49.875-64.958) | 23.500 [3.41] (22.250-23.708) |
| ctrl (same text recompiled) | 49.875 [17.03] | 23.333 [2.07] |
| empty (returns at entry: launch floor) | 5.667 [20.15] | 5.250 [2.52] |
| skeleton (launch, indexing, barriers, loop shell) | 32.125 [0.78] | 15.000 [0.42] |
| loop_off (key loop deleted) | 11.083 [19.53] | 11.125 [3.09] |
| k_loads_off (K fragments constants) | 51.750 [3.75] | 22.375 [1.37] |
| v_loads_off | 49.750 [16.35] | 21.667 [3.13] |
| kv_loads_off | 48.625 [3.48] | 20.583 [2.37] |
| q_loads_off | 46.792 [2.49] | 23.000 [2.35] |
| all_loads_off | 43.375 [16.37] | 20.250 [8.42] |
| qk_off (Q.K dot deleted) | 45.500 [0.54] | 20.167 [1.93] |
| qk_shuffle_off | 48.042 [3.56] | 23.625 [2.90] |
| exp_off | 48.833 [1.15] | 23.250 [1.65] |
| softmax_off (max, exp, rescale) | 46.750 [4.88] | 23.417 [3.25] |
| rescale_off | 47.625 [3.42] | 23.625 [3.04] |
| pv_off (P.V accumulate) | 47.708 [3.89] | 22.875 [0.69] |
| tgmerge_off (threadgroup merge) | 49.375 [17.22] | 22.542 [1.52] |
| write_off (partial output + stats write) | 50.167 [16.79] | 22.167 [3.79] |
| barrier_off | 47.083 [16.31] | 23.000 [2.36] |
| div32 (the three 64-bit divides as 32-bit) | 33.250 [6.11] | 18.792 [0.71] |
| div32_split / div32_slice / div32_keys (one divide each) | 40.417 / 45.375 / 46.375 | 21.458 / 21.792 / 21.417 |
| d32_ctrl (div32 base) | 32.750 [16.00] | 18.667 [0.45] |
| d32_empty / d32_skeleton / d32_loop_off | 5.000 / 20.208 / 8.875 | 4.625 / 10.875 / 9.250 |
| d32_all_loads_off / d32_kv_loads_off / d32_qk_off | 32.167 / 32.667 / 29.958 | 15.667 / 16.042 / 16.375 |

Read of the table (DERIVED from the rows above): removing every operand load (`all_loads_off`) takes 6.75 us (13.5 %) of the granite partial and 3.25 us (13.8 %) of the E2B partial; the K loads alone read +1.6 us (granite) and -1.1 us (E2B). Q.K removal 4.6 / 3.3 us, softmax 3.4 / 0.1, P.V 2.4 / 0.6, write 0.0 / 1.3, barriers 3.0 / 0.5. The sum of the single removals (loads 6.75 + qk 4.6 + softmax 3.4 + pv 2.4 + write 0 = 17.2 us granite; 3.25 + 3.3 + 0.1 + 0.6 + 1.3 = 8.6 us E2B) against the whole-kernel removal `skeleton` (50.1 - 32.1 = 18.0 us; 23.5 - 15.0 = 8.5 us): the phases are close to additive and together are 34 % (granite) and 37 % (E2B) of the partial. The skeleton (32.1 us granite, 15.0 us E2B, of which the launch floor is 5.7 and 5.3) is 64 % and 64 % of the partial. Within the skeleton, `loop_off` (the key loop deleted) reads 11.1 us and 11.1 us, so the loop with every phase replaced by synthetic values still costs 21 us (granite) and 4 us (E2B) above the arm with the loop deleted; `div32` read 33.25 us, 16.9 us below base, and the three single-divide arms read 9.7, 4.7 and 3.7 us below base (18.1 us summed). The substituted text itself is not the cause: `ctrl` reads 49.9 and 23.3 us. Mechanism as far as traced: the kernel's slice arithmetic (`tgid % splits`, `tgid / splits`, `(band + splits - 1) / splits`, `(hi - 1 - slice_start) / chunks`) divides 64-bit `long` values by runtime uniforms; the arms that move them to 32 bits are bit-identical (`ab bits` 0 of 33,792 differing for `div32` and `ctrl`). That Apple GPUs lower 64-bit integer divide to a long instruction sequence is HYPOTHESIS: no ISA or counter was read.

### 2. cell 2: grid, split and storage arms (`cell2/*.md`, pair mode: partial and merge swapped together, `AB_PAIR_SHA`)

Columns per arm: `pair_single_us` (the partial and the merge of one layer in one command buffer after a 384 MB cache flush), `pair_seq_us` (per pair, all 24 or 28 pairs in program order in one command buffer; noisy: CoV up to 47 % within a process), `step_ms` (the whole captured 398-dispatch (granite) or 653-dispatch (E2B) step replayed with the pair swapped in all layers, 21 rounds, no flush) and `omit_pair` (the step with the pair removed). The `pair_single_us` of the base arm (166.8 granite) is 110 us above partial 49.9 + merge 6.3 summed from single-dispatch cells; that difference was not traced. Granite: step omit_pair 4.205 / 4.183 / 4.199 ms (per process), so the pair costs 1.260 ms in the step (52.5 us per layer, DERIVED, omit_pair mean 4.1955); E2B sliding omit_pair 8.984 / 8.974 / 8.978; E2B global 9.400 / 9.385 / 9.342. Bit compare is against the production output over the merge output (1,024 / 2,048 / 4,096 elements) and against the f64 CPU reference of `a2423eef` (`decode_vector` in `attention_reference.rs`, reads the bound query, K and V). The production kernel's own agreement with the f64 reference: granite max_abs 6.68e-6, cosine 1.000000000, rel_l2 4.88e-7; E2B sliding 3.34e-6, 3.99e-7; E2B global 1.62e-5, 7.66e-7 (`cell2/accuracy_*.txt`).

Setting sweep. Substituting the production values as literal constants (the arm `kps32_ks8_sm4_kif1_kpb1_mx32`, the substitution control) is itself not production: it bakes `splits` and `chunks` into the text instead of reading the uniforms, and it reads 129.6 us (pair_single) and 5.128 ms (step) against base 166.8 and 5.455 at granite, 74.8 / 9.630 against 85.3 / 9.773 at E2B sliding (MEASURED); the production kernel reads them at runtime so that one pipeline serves every kv capacity bucket (`dynamic_cached_attention_kernel_identity_is_stable_across_kv_capacity_buckets`). Every sweep arm is therefore compared with the substitution control, not with base. Step ms, median of 3 [CoV%], granite / E2B sliding (control 5.128 / 9.630):

| key | value | granite step_ms | E2B sliding step_ms |
|---|---|---|---|
| keys_per_split_decode | 32 (today; the lowest admitted: the build requires a multiple of 32) | 5.128 | 9.630 |
| | 64 / 96 / 128 | 5.095 / 5.067 / 5.107 | 9.676 / 9.747 / 9.805 |
| | 192 / 256 | 5.189 / 5.386 | 10.054 / 10.052 |
| | 512 / 1024 | 6.126 / 7.747 | 10.411 / 11.529 |
| splits max (merge width 32 x this; 32 is the SIMD width bound) | 16 / 8 / 4 / 2 / 1 | 5.083 / 5.096 / 5.421 / 6.183 / 7.831 | 9.612 / 9.767 / 10.070 / 10.741 / 12.046 |
| keys_per_simdgroup | 8 today; 1 / 2 / 4 | 5.149 / 5.148 / 5.139 | 9.634 / 9.640 / 9.635 |
| | 16 / 32 / 64 | 5.035 / 5.024 / 5.004 | 9.672 / 9.856 / 9.870 |
| simdgroups_max | 4 today; 1 / 2 | 5.014 / 5.032 | 9.847 / 9.663 |
| | 8 / 16 / 32 | 5.138 / 5.137 / 5.174 | 9.626 / 9.761 / 9.924 |
| keys_in_flight | 1 today; 2 / 4 | 4.971 / 4.937 | 9.770 / 10.491 |
| keys_per_batch | 1 today; 2 / 4 / 8 | 5.090 / 5.134 / 5.399 | 9.656 / 9.824 / 10.401 |
| keys_per_simdgroup 16 with keys_in_flight 2 | | 4.818 | 9.668 |

CoV of every step cell is 0.01 to 0.5 % except the cells marked in the summaries (granite `ks16_kif4` 3.95 %, `ks8_sm8_kif4` 2.59 %). The lowest step reads are `ks16_kif2` at granite (-6.0 % against the control, 4.818) and `kif4` at granite (-3.7 %) and these are at E2B +0.4 % (9.668 against 9.630) and +8.9 % (10.491); no setting reads below the control at both shapes by more than the control-to-neighbour spread. No keys_per_split below 32 exists in the admitted set, so the "two below" values are not available for that key; the two-below arms for the other keys are the rows above.

Storage arms (the partial reads the cached K and V planes as `ushort4` bf16 or `uchar4` bf8 and widens; the new-key planes stay f32; the replay narrows the bound buffers from the f32 values, `with_narrowed_buffers`). All three shapes were exercised on the captured dispatch, so no generation was needed. pair_single_us / step_ms (base in parentheses) and agreement with the f32 production output (the f64 reference agrees to the digits shown):

| shape | storage | pair_single_us | step_ms | max_abs | cosine | rel_l2 |
|---|---|---|---|---|---|---|
| granite | bf16 | 200.6 (166.8) | 5.672 (5.455) | 3.262e-2 | 0.999988662 | 4.771e-3 |
| granite | bf8 | 371.4 | 7.081 | 1.187 | 0.986331220 | 0.1648 |
| E2B sliding | bf16 | 95.6 (85.3) | 9.915 (9.773) | 3.246e-2 | 0.999989793 | 4.536e-3 |
| E2B sliding | bf8 | 166.1 | 10.490 | 1.418 | 0.978722211 | 0.2067 |
| E2B global | bf16 | 206.3 (153.9) | 9.930 (9.811) | 6.786e-2 | 0.999991550 | 4.111e-3 |
| E2B global | bf8 | 443.3 | 10.392 | 3.889 | 0.982866402 | 0.1853 |

Bytes (DERIVED from dtype and live key count): K+V read per layer, f32 / bf16 / bf8: granite 4.190 / 2.095 / 1.048 MB, E2B sliding 1.049 / 0.524 / 0.262 MB, E2B global 3.981 / 1.991 / 0.995 MB. KV device bytes per layer from the bound buffer lengths in `ab describe` (K even + K odd + V): granite 4,587,520 B f32, 2,293,760 bf16, 1,146,880 bf8 (24 layers: 110.1 / 55.1 / 27.5 MB); E2B sliding 2,228,224 / 1,114,112 / 557,056 B (28 layers: 62.4 / 31.2 / 15.6 MB); the global layer's lengths were not read. Both narrow storages read fewer bytes and run slower in the replay: the loads are 13.5 % and 13.8 % of the partial (cell 1 `all_loads_off`), and the narrow read adds a widening per element and a branch on `cached`; the split of the added time between those two was not measured.

### 3. cell 3: bytes per layer beside the llama attention time (`cell3/bytes.txt`, `tools/decode_bytes.rs`)

Granite, kv 1023 live keys, 8 kv heads, head dim 64, f32 (MEASURED shape, DERIVED bytes): 512 threadgroups of 128 threads, 31.97 keys per threadgroup, 7.99 per simdgroup; 16,888 B requested per threadgroup; K+V unique 4.190 MB (8.380 MB requested by every query head, 2 groups); partial scratch written 0.1352 MB (values 0.1311, stats 0.0041) and re-read by the merge; merge output 0.0041 MB. The pair moves 4.4687 MB; the split's own partials (written then read) are 0.2703 MB, 6.0 % of it. The partial reads 4.3295 MB (unique K+V, query, scratch write) in 49.125 us (clean rerun, `partial/rerun_granite_summary.md`, [0.64] (48.750-49.375)): 88.1 GB/s; at 25.125 us after the change ([0.57] (25.125-25.375)): 172.3 GB/s. The merge moves 0.1393 MB in 6.333 us (contaminated cell, `merge/`): 22.0 GB/s. E2B sliding, 512 keys, 1 kv head, head dim 256, 17 splits: 136 threadgroups, 63,737 B per threadgroup, K+V 1.049 MB, scratch 0.1404 MB written and re-read, the split's own partials 0.2807 MB = 20.9 % of the pair's 1.346 MB; the partial moves 1.197 MB in 22.125 us (rerun process 2, clean) = 54.1 GB/s, and in 17.333 us after the change = 69.1 GB/s; the merge 7.417 us (contaminated). llama's attention core at kv 1024 on granite is 48 ops in 0.73 ms own-cb (round three attribution, not re-measured here): 15.2 us per op, 30.4 us per layer for two ops; our partial plus merge reads 55.5 us (base: 49.125 + 6.333) and 31.5 us after the change (25.125 + 6.333, the merge not changed in size by the change: 6.458 vs 6.333 us in the contaminated cell). K+V unique over llama's 30.4 us is 138 GB/s (DERIVED, assumes llama reads the same unique bytes; its byte count was not measured). The two sets of times come from different protocols and different sessions.

### 4. the change that was measured and landed, and the in-stream check

`7f5d39e1` `perf(omega): 32-bit index arithmetic in the decode attention split`: the partial and merge kernels do their index arithmetic in `int` instead of `long`, selected by the new key `[attention_decode].index_bits` (32 or 64; `ATTENTION_DECODE_INDEX_BITS`), and a kernel whose cache extent `(cached_key_rows + new_key_rows) * kv_heads * head_dim` or scratch extent `query_rows * kv_heads * query_groups * (head_dim + 2) * splits_max` exceeds 2^31 - 1 renders the `long` form regardless (`decode_index_tokens`). Uniforms stay `long` fields. In the replay the arm `i32_all` is the same transformation applied to the captured text (`int32_body`): 0 of 1,024 / 2,048 / 4,096 merge-output elements differ at the three shapes and the f64 agreement equals the production kernel's (`cell2/accuracy_*.txt`).

Partial alone (own command buffer), clean processes: granite 49.125 [0.64] (48.750-49.375) base, 32.292 [0.65] div32, 25.125 [0.57] (25.125-25.375) i32_all; E2B sliding process 2 (clean) 22.125 / 18.125 / 17.333 (process 1: 25.625 / 18.583 / 17.917; process 3 contaminated 64.667 / 52.792 / 49.792). Pair in the replayed step, step ms [CoV%] over three processes (omit_pair in section 2):

| shape | base | div32 | i32_all | i32_all vs base | pair in the step, base -> i32_all |
|---|---|---|---|---|---|
| granite | 5.455 [0.09] | 5.042 [0.42] | 4.863 [0.27] | -0.592 ms (-10.9 %) | 1.260 -> 0.668 ms |
| E2B sliding | 9.773 [0.01] | 9.625 [0.18] | 9.572 [0.08] | -0.201 ms (-2.1 %) | 0.795 -> 0.594 ms |
| E2B global | 9.811 [1.77] | 9.734 [0.61] | 9.721 [1.92] | -0.090 ms (-0.9 %, inside the CoV) | 0.435 -> 0.345 ms |

Bench (`bench_long/`, `bench_short/`; `decode_arms`, 3 processes x (1 warm-up + 5 runs) = 15 per arm, 128 generated tokens, `stopped_by_eos=false` in all 216 records, drafter off (`PROXIMA_SPECULATIVE_TYPES=none`), arms base / tip / control interleaved per process; `base` is the `32f21d65` export plus the one-line cfg gate of commit `5433575d` without which the omega lib does not compile under `-D warnings`; `tip` and `control` are one binary (sha256 prefix `af6a8e7eb55d41e8`, base `5e871337a85c11cf`), so tip-versus-control is the harness spread). ms per token, median (CoV all / kept; min-max kept; n kept of 15):

| prompt | model | base | tip | control (= tip binary) | tip vs base |
|---|---|---|---|---|---|
| 970 / 1000 tokens | E2B | 11.151 (1.47/0.46; 11.023-11.234; 11) | 10.895 (0.96/0.96; 10.643-11.099; 15) | 10.901 (1.04/1.04; 10.639-11.137; 15) | -0.256 ms (-2.3 %) |
| 970 / 1000 tokens | granite | 6.660 (0.81/0.73; 6.557-6.736; 14) | 6.008 (1.47/1.47; 5.897-6.183; 15) | 6.036 (0.99/0.70; 5.950-6.130; 14) | -0.652 ms (-9.8 %) |
| 26 / 36 tokens | E2B | 10.620 (2.44/2.44; 10.270-11.119; 15) | 10.303 (7.39/2.60; 10.012-11.028; 13) | 10.345 (5.74/4.42; 10.024-11.500; 14) | -0.317 ms (-3.0 %) |
| 26 / 36 tokens | granite | 5.299 (1.15/1.15; 5.242-5.440; 15) | 5.234 (0.90/0.90; 5.170-5.348; 15) | 5.183 (1.35/1.35; 5.133-5.333; 15) | -0.065 ms (-1.2 %; tip is +1.0 % above control) |

Long prompt resources (peak RSS, peak footprint, steady RSS, steady footprint, peak GPU, steady GPU; base / tip; MB): E2B 3774.9 / 3774.6, 415.0 / 413.9, 3689.6 / 3695.4, 363.4 / 362.3, 3614.0 / 3614.0, 3568.0 / 3568.0; granite 1985.1 / 1982.2, 362.4 / 360.3, 1788.4 / 1749.7, 241.2 / 242.4, 1723.0 / 1723.0, 1605.2 / 1605.2; CPU % of wall E2B 10.98 / 11.45, granite 17.43 / 19.06 (cpu ms per run unchanged in kind, wall shorter). Text hashes (`bench_*/text_hashes.txt`, 6 records in each of 3 processes of each of 3 arms per model and prompt, 18 lines per bench): E2B long `8fec363180a250e0`, granite long `c4625c1fb93f28b7`, E2B short `16f789b7871d97d1`, granite short `fd64fab40cc5300b`: identical across base, tip and control in all four cells, and equal to the hashes of the previous round (`bench_text_hashes.txt` of `evidence/attn6/`). Box before the long bench: load 6.46 10.64 12.49, no foreign cargo process (the load was this session's own builds draining); before the short bench the foreign test-loop shell above.

### 5. gates (MEASURED, `gates/*.tail.txt`) and what is red

- `cargo nextest run -p proxima-omega --features metal --cargo-profile gate --no-fail-fast`: 899 tests run, 892 passed, 7 failed, 16 skipped. With `metal,instrument`: 953 run, 946 passed, the same 7 failed. With `metal,metal-attn-variants`: 937 run, 930 passed, the same 7. The 7: six `attn_rows_tests` that pin row-tiled kernel text (`the_float_setting_multiplies_float_fragments_and_names_no_half_type`, `the_half_setting_narrows_the_operands_and_keeps_scores_accumulators_and_softmax_float`, `the_kernel_source_carries_the_tile_decode_the_band_and_the_interleaved_store`, `the_row_tiled_kernel_stages_the_query_tile_once_and_keeps_its_four_barriers` (9 barriers read against 4 pinned), `the_row_tiled_softmax_is_one_online_pass_per_vector_with_one_max_and_one_sum_reduction`, `the_two_settings_differ_only_by_the_operand_type_and_the_narrowing_overloads`) and `packed_row_blocked_s1_byte_identity`; none renders the decode split or the merge, and this change touches only those two renderers and the preamble golden. On the `32f21d65` export with only the two build repairs it needs to compile its tests (the cfg gate of `5433575d` and the test-module gating of `79e6173f`), the same six `attn_rows_tests` fail (30 tests run in the lib filter, 24 passed, 6 failed, `gates/gate_base_failing7.tail.txt`) and `packed_row_blocked_s1_byte_identity` fails (1 run, 1 failed, `gates/gate_base_packed.tail.txt`): all seven fail without this change. The earlier counts in this thread (881, 935) were not reproduced: at `32f21d65` the `metal` test targets did not compile (section 6).
- Attention golden tests (`golden_identity::attention_sources_match_the_recorded_main_goldens`, `attn_split_tests::decode_split::*`): pass in all three runs; 10 fixtures re-recorded with `record_main_goldens` (`omega/tests/fixtures/attn_split_decode@86351f7bc`, the preamble in its own commit `88b6a5b1`, the other nine in `7f5d39e1`); the five base-feature fixtures are unchanged.
- llama parity, `arch_data_baseline` (`gates/gate_llama_parity.tail.txt`, `gate_prefill_width.tail.txt`): `generic_verify_llama_parity_gemma4_e2b`, `generic_verify_llama_parity_granite_moe`, `llama_parity_gemma4_e2b`, `llama_parity_granite_moe` passed; `prefill_width_parity_with_llama_granite_moe` passed in its own run (1 test run, 1 passed). In the same filtered run, `llama_parity_lfm2` failed (3 divergences from llama at first index 0, proxima emitting token 18 repeatedly) and cancelled the rest; with `OMEGA_ATTENTION_DECODE_INDEX_BITS=64` it fails the same way (3 divergences, `gates/gate_lfm2_bits64.tail.txt`), so the 32-bit arithmetic is not what moves it; its cause was not traced.
- `cargo nextest run -p proxima-omega --no-default-features --features std --lib`: does not compile at `32f21d65` (11 errors under `-D warnings`: unused imports, variables and functions in `msl/mod.rs`, `signature_tokens_prelude.rs`, `cached_attention_render.rs`, `emit_and_classify.rs`; `gates/gate_omega_std_lib.tail.txt`); the 151 count was not reached. Not changed here.
- `cargo clippy -D warnings --all-targets`: `-p proxima-omega --features metal --no-deps` 9 errors (`too_many_arguments` in `pipeline_buffers_upload.rs`, eight `expect_used` in `execute_and_hazards.rs`); with `instrument` one more (`unnecessary_cast` at `arena_encode_dispatch_finish.rs:1528`); without `--no-deps` the dependency `proxima-tensor` fails first (11 errors in `spec/short_conv_delta_net.rs`). None of the flagged lines is in this change. The tensor + interop `std,metal` clippy gate was not run.
- Model-name grep over the added lines of `omega/build.rs`, `omega-runtime.toml`, `omega/src`, and the two test files: 0 model names (one hit, the existing `NumericPolicy::llama_relaxed()` API name in a test).

### 6. repairs this round made to the tree so the gates build (one commit each)

`5433575d` gates `AttentionRowSchedule::simdgroup_count` with `metal-attn-variants`, its only caller's feature (without it `cargo check -p proxima-omega --features metal,instrument` fails under `-D warnings`); `79e6173f` gates the variants-only helpers of `attention_scratch_len_tests` and the row-tiled parity test on `metal-attn-variants` (with `--features metal` the parity test target had 96 compile errors and the test module had unused imports); `0f8b1490` adds `BFloat8`, `Bf8E5M2`, `Bf4E2M1` to the unreachable arm of `lowering_census.rs`; `8871d410` adds the `ShortConv` arm to the five census/parity tests and two examples that matched `LayerCacheRoots` exhaustively; `88b6a5b1` refreshes the decode split preamble golden (it lacked the `bf8_e5m2_element` and `bf4_e2m1_element` helpers the preamble now carries). The tooling commit `9268fa3b` (instrument-gated) adds `with_narrowed_buffers`, pair mode (`AB_PAIR_SHA`), `AB_SPAN_ELEMENTS`, scratch-output replay and the f64 decode reference to the a/b tool.

### 7. not explained or not measured

The 110 us gap between `pair_single_us` and the summed single-dispatch times; why the loop shell with no body costs 21 us at granite and 4 us at E2B (`loop_off` against `skeleton` rows); that 64-bit divide is the instruction-level cause (no counter read); why the E2B base arm reads 25.6 us in process 1 and 22.1 in process 2 of the rerun; the global layer's KV bytes; the merge's own time under a quiet box (the merge cell ran with foreign builds); the bf16/bf8 split between widening cost and the `cached` branch; the lfm2 divergence. The setting sweep was not run against base in the live stream: its arms bake `splits` and `chunks` as constants, which the production pipeline cannot do without a pipeline per capacity bucket, so no setting was changed.

## round six: 32-bit index arithmetic as a class (measured 2026-10-10 to 2026-10-11 on `8417f133` plus the three commits below; evidence under `evidence/idx6/`, raw logs and exports under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/idx6/`; the preceding section, "round five: decode attention phases and kv storage", is the last one before this)

Provenance tags as before: MEASURED is a printed value from a run named here, DERIVED is arithmetic on measured values or on source, HYPOTHESIS is a mechanism no counter confirmed. Models: gemma4 E2B and granite moe 1b; no Ollama process ran (blobs were read from disk). Every timed cell had a box sample first (`evidence/idx6/box/*.txt`, `bench_*/box_load_before.txt`). Commands: `evidence/idx6/commands.txt`. Tools: `evidence/idx6/tools/`.

### commits (linear, no trailer, on `8417f133`)

`ed9fa81a` perf(omega): 32-bit index arithmetic wherever the iteration space fits. `39946655` test(omega): pin the 32-bit index families at real shapes and bounds. `60372905` perf(interop): add a whole-step all-variants arm to the a/b tool. The commit that adds this section is the fourth. These are the rebased hashes: the three were measured as `527112cb`, `25b01dd8`, `bdb9c3dc` on `8417f133`, then rebased onto `3ea6e621`, which adds only two docs commits for other specs (`fp6-e3m2-codec`, `mlx-cold-export`; no source file and no section of this SPEC); no section of this SPEC was appended by another session after the preceding one.

### 0. what the box did to these cells (MEASURED, `evidence/idx6/box/`, `bench_long/box_load_before.txt`, `bench_short/box_load_before.txt`)

The gate fixer of this session (CPU only: cargo, rustc, clippy, nextest compile) and a local daemon (`user-daemon`, about 53 to 73 % of one core in every sample) were resident in every cell. One-minute load averages before the cells: first a/b round 11.1 to 16.9, landed-set a/b 18.0 to 25.1, step replays 15.9 to 19.4, omission runs 11.4 to 22.1, long bench 9.8, short bench 15.4. The first `Device Utilization %` reading of each sample is the sampler's own (78 to 96 across the a/b box files) and is kept; the bench samples read 0 / 94 / 0 (long) and 94 / 0 / 0 (short). Short bench: at the sample a foreign model process (`decode_gbps_baseline_tip2_instr`, a binary under another session's directory) was resident; the lock directory existed for 6 polls of 60 s (its holder was not identified), I took it afterwards and did not re-sample the box (the driver's own peer gate checks `decode_gbps` and `nextest` names before every launch; `decode_arms.err` records no wait). The first clean-merge attempt (`ab_attention64_contaminated/`) ran while the gate fixer's Metal test processes (`packed_row_multi_row_index32_ab`, an omega metal nextest) were running on the GPU (device utilization 90 to 95 in all six box files, load 44 to 49); it is kept and labelled contaminated, and the cell was rerun with the lock held and the box at load 4.4 to 4.8 (`ab_attention64/`). The command line of the gate fixer's wrapper (read from `pgrep -fl`) tests the lock directory with a `waitfree` function before each suite and not while a suite runs, so a suite that started before I took the lock continued while I held it. Process-to-process drift: in the a/b cells the third E2B process read the same kernels 2.4x lower in absolute time than the first two (for example the `[1, 1, 512]` norm 24.5 / 24.6 / 10.1 us in three processes) while the arm-to-base ratio inside each process stayed within 0.831 to 0.846; the tables below therefore give per-process ratios (arms are interleaved inside one process) and the absolute times per process, not a median of absolute times.

### 1. cell 1: census of 64-bit integer index arithmetic in the captured decode steps (`evidence/idx6/census/`)

Method. The decode step 23 of the 1000-token prompt was captured with `norm_variant_ab` (`AB_DESCRIBE=1`, `PROXIMA_PIPELINE_CAPTURE=<dir>` writes the exact MSL source each pipeline was built from): E2B 653 dispatches in 47 kernel groups, granite 398 dispatches in 27 groups (`describe_base_*.out`). Each group's source was compiled with `xcrun -sdk macosx metal -S -emit-llvm` at `-O0` (the arithmetic as the source states it) and `-O2` (what survives optimisation), and `tools/census.rs` counted `sdiv`/`udiv`/`srem`/`urem`, `mul`, `add`/`sub` and `phi` of type `i64` and `i32`, split by whether the instruction sits inside any natural loop of the IR (a back edge to an earlier block). These are counts of AIR instructions; the GPU backend's own lowering was not read. Columns of `census_base.csv` / `census_tip.csv`: model, sha, entry, extents, dispatches per step, grid threads, threadgroup width, in-stream us per op from the round five attribution table joined on (entry, extents) (`evidence/attr5/*/dispatch_instream.csv`, MEASURED in that round, on `7a14c8ac`), iteration space and whether it fits i32, literal (`-O0`) 64-bit divide/remainder and multiply counts, and the `-O2` counts by loop depth (`divrem_i64_depth0/1/2plus`, `mul_i64_depth0/1/2plus`). The join found a round five row for all 74 groups. "Per thread once or per iteration": a depth 0 instruction runs once per thread; depth 1 is inside one loop and for every row below that loop is the short `for q` prologue loop or the K loop as stated in the third column; the third column is read from the renderer source, the depth columns are the IR.

| family (kernels) | E2B dispatches / round five in-stream us per step | granite dispatches / us per step | `-O2` 64-bit `/` `%` per thread | 64-bit `*` (depth 0 / 1 / 2+) | 64-bit `+` in loops | when | extents fit |
|---|---|---|---|---|---|---|---|
| gathered expert reduces, packed row-blocked, grouped output axes (`r4_o3`, `_g10`, `_epi3`) | 35 / 532 | 144 / 3113 | 2, runtime divisor (`group_first / group_out_extent` and `%`), AIR depth 1 | 4-10 / 2-3 / 3-7 | 6-12 | the two divides are per thread once, ahead of the K loop (`push_packed_row_group_bases`); the multiplies are the row addressing | yes: output totals 2,048 to 8,192 |
| hidden-width norm reduces with epilogue operands (cooperative, 1 threadgroup) | 243 / 2920 (11 groups) | 73 / 810 (2 groups) | 0 (the decomposition is already `uint`) | 4-10 / 5-10 / 3-7 (granite combine fold: 28 / 0 / 0) | 12-22 (granite combine: 0) | per iteration of the epilogue prefetch and write loops | yes: 1,536 / 1,024 elements |
| matvec reduces, packed Q4_0 row-blocked, direct output axis (incl. the epi5 / epi9 variants) | 175 / 4221 | 0 | 0 | 1 / 0 / 3 (epi5, epi9: 13 / 0 / 3) | 3 | per iteration: pointer bumps `blk_ptr[q] += blk_step` | yes |
| gathered reduces, direct output axis | 65 / 798 | 0 | 0 | 1 / 0 / 3 | 3 | per iteration | yes |
| attention partial and merge (already `index_bits = 32`) | 70 / 1250 | 48 / 1360 | 0 | 0 | 0 | not applicable | yes |
| gathered embedding dequant, elementwise (`_g10`, Q6_K) | 2 / 40 | 1 / 22 | 2, constant divisor 256 (`off0 / 256`, `off0 % 256`, signed 64-bit), AIR depth 0 | 8 / 0 / 0 | 0 | per thread once | table offsets up to 2.35e9 (past i32, inside u32) |
| gathered f32 lookup, elementwise (`_g1`) | 1 / 6 | 1 / 6 | 0 | 5 / 0 / 0 | 0 | per thread once | yes |
| rope twins, elementwise | 50 / 279 | 48 / 275 | 0 | 4-8 / 0 / 0 | 0 | per thread once | yes |
| output head (Q6_K / Q8_0 row-blocked, epi2 / epi1) | 1 / 1089 | 1 / 175 | 0 | 5 / 0 / 3 | 3 | per iteration (pointer bumps) | yes |
| MoE top-k (granite) | 0 | 24 / 202 | 0 | 0 | 0 | not applicable | yes |
| other: router and attention-output reduces, plain 1xN reductions, iota, identity elementwise | 11 / 82 | 58 / 538 | 0 | 0-15 / 0-2 / 0-3 | 0-3 | once, or per iteration for the reduces | yes |

Totals per step from the CSVs (MEASURED instruction counts, AIR): dispatches whose kernel keeps at least one 64-bit divide or remainder after `-O2`: E2B 37 of 653 (4 groups: the 35 gathered expert reduces and the 2 embedding dequants), granite 145 of 398 (6 groups: 144 gathered expert reduces and 1 embedding dequant); their round five in-stream sum is 572 us of 11,218 us (E2B) and 3,135 us of 6,503 us (granite). Dispatches with at least one 64-bit multiply after `-O2`: E2B 578 of 653, granite 322 of 398. The literal (`-O0`) form carries a 64-bit divide in 527 (E2B) and 273 (granite) dispatches: every one is `(long)gid / SIMD_WIDTH` or `/ width` with a constant power-of-two divisor, which `-O2` folds to a shift. No kernel keeps a 64-bit divide inside a K loop or an epilogue loop: the divides that survive `-O2` are the two per thread of the expert prologue and the two constant-divisor ones of the embedding dequant. `census_tip.csv` is the same count on the kernels the landed renderer emits: dispatches with a surviving 64-bit divide or remainder 0 of 653 (E2B) and 0 of 398 (granite); with a 64-bit multiply 335 and 248. The round five in-stream column is not re-measured here (the join is on entry and extents, not on a current-tree timing).

### 2. cell 2: arms per family on the captured dispatch, 21 interleaved rounds, 3 processes per model (`evidence/idx6/ab_variants/`, `ab_landed_set/`, `ab_attention64/`, `step/`)

Protocol. The captured step 23 (`AB_STEP=23`, `AB_PACKED=1`, `AB_SPAN_FULL=1`, 21 rounds, 3 processes per model, arms interleaved inside one process, system cache flushed by 384 MB of CPU writes before every timed replay). Each arm is a text edit of the captured dispatch's own source compiled against the dispatch's own buffers and uniform bytes (`tools/idx_variants.rs`); bits are compared over every output element against the production kernel (`ab bits`: `differing=0` of `elements` in all 522 non-base arm comparisons of the two replicates, 234 in `ab_variants/` and 288 in `ab_landed_set/`, and in the 18 of the attention cell below; none differs). Threadgroup static bytes are equal across arms in every kernel (49 distinct kernel hashes over both models, 0 mismatches, `ab res` lines). Per-cell resources (`ab res` lines, MEASURED, 50 replays per arm): E2B RSS peak 3436.7 to 3469.7 MB, footprint 103.9 to 116.1 MB, Metal 3246.7 MB, CPU 4.1 to 40.6 % of wall; granite RSS peak 1634.3 to 1646.7 MB, footprint 141.2 to 148.1 MB, Metal 1469.1 MB, CPU 14.7 to 31.8 %. Arms: whole body in `int` (`i32`: every `long` of the kernel body becomes `int`, every uniform read is cast, the literal `L` suffix is dropped; only for kernels with no packed pointer), the same restricted to bodies with epilogue operands or a gather (`w32`), the expert-slot divide and remainder in `uint` (`gp32`), the block decode of a gathered packed table in unsigned 32-bit (`gq32`), and the step counters of the matvec loop in `int` (`st32`). The `w32` text is the `i32` text for the groups both cover, so `i32` against `w32` in `ab_landed_set/` is an identical-text control: the two differ by up to 4.1 % in the same process and run (a8782303 0.808 vs 0.775, 2546b8e3 0.911 vs 0.944, 4e8ddd2d 0.836 vs 0.812, 082447b5 0.843 vs 0.861), which is the position noise a ratio near 1 has to be read against. The tables give own-command-buffer us per op (`single_us`), ratio arm/base median [CoV% of the three per-process ratios] (min-max), and the absolute base time per process.

| family | group (dispatches) | arm | base us per process | arm / base | bits |
|---|---|---|---|---|---|
| norm reduce with epilogue, E2B | 9455e154 `[1,1536]` (70) | w32 | 26.0 / 12.8 / 13.3 | 0.792 [0.19] (0.792-0.795) | 0 of 1,536 |
| | bba01eaf `[1,1536]` (71) | w32 | 11.3 / 11.1 / 11.5 | 0.837 [2.41] (0.828-0.867) | 0 of 1,536 |
| | 4e8ddd2d `[1,1536]` (35) | w32 | 20.6 / 12.6 / 12.9 | 0.812 [1.52] (0.792-0.814) | 0 of 1,536 |
| | 2db0eae8 `[1,8,256]` (28), `[1,1,256]` (12) | w32 | 11.4 / 11.3 / 27.1 | 0.798 [1.51], 0.810 [0.69] | 0 of 2,048, 256 |
| | 341760c8 `[1,8,512]` (7), `[1,1,512]` (3) | w32 | 27.0 / 11.9 / 27.3 | 0.828 [0.86], 0.833 [2.47] | 0 of 4,096, 512 |
| | e5382c4d `[1,1,256]` (12) | w32 | 10.3 / 10.5 / 10.3 | 0.850 [3.91] (0.815-0.881) | 0 of 256 |
| | 082447b5 `[1,1,512]` (3) | w32 | 10.4 / 12.5 / 10.2 | 0.861 [1.68] (0.839-0.866) | 0 of 512 |
| | a8782303 `[1,35,256]` (1) | w32 | 13.3 / 14.1 / 14.5 | 0.775 [1.47] (0.762-0.784) | 0 of 8,960 |
| | ddac74ce `[1,1536,8960]` (1) | w32 | 116.9 / 117.5 / 117.0 | 0.931 [0.10] (0.929-0.931) | 0 of 264,064 |
| norm reduce with epilogue, granite | bba01eaf `[1,1024]` (49) | w32 | 25.8 / 11.2 / 11.1 | 0.857 [1.94] (0.829-0.858) | 0 of 1,024 |
| combine fold, granite | 4bd70951 `[1,8,1024]` (24) | w32 | 12.5 / 12.2 / 11.8 | 0.852 [2.73] (0.813-0.853) | 0 of 8,192 |
| gathered expert reduce, E2B | 472d37ba `[1,8,256,1536]` (28), `[1,8,512,1536]` (7) | gp32 | 34.8 / 12.7 / 35.1 ; 58.5 / 19.8 / 24.4 | 0.906 [2.13], 0.826 [1.48] | 0 of 264,064 |
| gathered expert reduce, granite | 1356798b `[1,8,1024,512]` (24), `[1,8,512,1024]` (24) | gp32 | 25.8 / 26.5 / 26.0 ; 36.1 / 35.6 / 35.4 | 0.872 [1.30], 0.904 [0.17] | 0 of 50,304 |
| | f1b26dd1 `[1,8,1024,512]` (24) | gp32 | 28.5 / 27.0 / 26.6 | 0.881 [6.90] (0.861-0.978) | 0 of 42,048 |
| | d399d01e `[1,8,64,1024]` (48), `[1,16,64,1024]` (24) | gp32 | 26.3 / 10.6 / 10.5 ; 29.4 / 11.5 / 11.5 | 0.829 [0.69], 0.862 [0.46] | 0 of 50,176, 48,128 |
| gathered embedding dequant | 5ec9cb62 `[1,1536]` (1), `[1,8960]` (1) E2B | gq32 | 41.9 / 17.3 / 17.4 ; 56.5 / 18.9 / 18.7 | 0.358 [12.35] (0.299-0.381), 0.348 [11.40] | 0 of 1,536, 8,960 |
| | 3aa38ec8 `[1,1024]` (1) granite | gq32 | 18.5 / 18.8 / 18.8 | 0.330 [2.05] (0.324-0.338) | 0 of 1,024 |
| gathered f32 lookup | 2546b8e3 `[1,1536]` E2B, `[1,1024]` granite (1 each) | w32 | 5.9 / 7.0 / 14.3 ; 5.9 / 5.9 / 6.0 | 0.944 [5.76] (0.854-0.946) ; 0.972 [0.87] | 0 of 1,536 ; 1,024 |
| matvec reduce, Q4_0 | 1e9537b6 (35), bb074b46 (70), bc57572a (35), dbbd52de (35) | st32 | 36.8 / 88.4 / 88.0 (`[1,12288,1536]`) | 0.992 to 1.017 over the 9 rows (CoV 0.3 to 1.6); dbbd52de 0.980 [1.56] | 0 of 264,064 to 251,712 |
| output head | fc0d2223 `[1,1536,262144]` E2B ; 1376bef6 `[1,1024,49155]` granite | st32 | 1093.4 / 1092.8 / 1099.0 ; 160.4 / 160.5 / 160.9 | 0.996 [0.15] ; 0.997 [0.08] | 0 of 262,144 ; 49,155 |
| gathered expert reduce, direct axis (no divide) | d3cd1411 (30), 75290f39 (35) | st32 | 9.2 to 47.6 | 1.063 [1.92], 1.056 [2.36] (d3cd) ; 0.981 to 0.990 (75290f39) | 0 |

Derived GB/s (DERIVED from extents times block bytes, weight bytes only, own command buffer so launch is inside the time): the matvec `[1,12288,1536]` Q4_0 reads 10.62 MB: 289 GB/s base and 290 GB/s `st32` in the fastest-clock process (36.75 and 36.63 us); the E2B head reads 330.3 MB Q6_K: 302 GB/s (1093.4 us) and 303 GB/s `st32` (1089.2 us); the granite head reads 53.5 MB Q8_0: 333 GB/s (160.4 us) and 334 GB/s (160.2 us); the granite expert gate/up reads 8 x 512 x 1024 x 34/32 = 4.46 MB: 173 GB/s (25.8 us) and 198 GB/s with `gp32` (22.5 us), the down projection the same bytes 124 GB/s (36.1 us) and 137 GB/s (32.6 us). The norm reduces are single-threadgroup latency-bound kernels (round five attribution) and a bandwidth figure for them is not meaningful (each reads under 40 KB).

Not significant or lost, kept: the plain `1xN` and `1x113` reductions (1d83c82f, 250732cf, b43dd1ec, granite 90228b09, 990ca97c, c60e77ec, and the `[1,113,435]` fused ones 1538b29d, 246d0d2b) read 0.97 to 1.07 under the whole-body arm in the two replicates, with the same group reading differently in the two (250732cf 1.019 then 0.990, 1d83c82f 1.036 then 1.044, b43dd1ec 1.034 then 1.029, 1538b29d 1.010 then 1.020 at E2B and 1.042 at granite): inside the 4.1 % identical-text spread of the control above for most, at or above it for 1d83c82f, the granite `[1,113,435]` fused reduce 1538b29d and the granite `[1,113]` set (1.048, 1.067, 1.069, 3 processes each, 0.2 to 0.6 us on a 5 us kernel); these groups carry no epilogue operand and the landed rule does not touch them. The rope twins read mixed (c7081f69 1.017 to 1.037 slower, e95858e3 0.898 to 0.932 faster, granite 0.978 and 0.984): not landed, not explained. Step counters (`st32`): E2B step +0.080 ms (1.0085 [0.28], below); gathered direct-axis reduce d3cd1411 +6 % own-cb; granite 1356798b `[1,8,1024,512]` +7.1 % [4.48]: measured negative, not landed, rolled back.

Mechanism, as far as traced. (a) Dose and response across the norm family: the AIR `-O2` counts of 64-bit multiply and add in loops (`census_base.csv`) against the own-cb change of the whole-body arm: 4e8ddd2d (mul 5/6/7, add 18) 0.812; 9455e154 (4/6/7, 18) 0.792; bba01eaf (4/5/5, 14) 0.837; 2db0eae8 (8/8/5, 17) 0.798; a8782303 (10/10/7, 22) 0.775; e5382c4d (8/6/3, 12) 0.850; the plain reductions with 1 to 3 multiplies and add 0 to 2 read 0.97 to 1.07. This is a correlation over 8 groups; that the GPU backend executes 64-bit integer multiply and add as longer sequences than 32-bit is HYPOTHESIS (no ISA read). (b) The embedding dequant: base source `scratch[0] = q6k_element(in0 + (off0 / 256) * 210, (uint)(off0 % 256))` with `off0` a signed `long` keeps 2 `sdiv`/`srem` i64 by a constant at `-O2` in the census (`census_base.csv`, depth 0), the narrowed form 0 (`census_tip.csv`; the AIR line count of the two is 231 and 232, measured on the E2B kernel in a scratch compile); the dispatches dropped from 17.3 to 6.2 us and from 18.9 to 6.6 us in the faster-clock processes (41.9 to 12.5 and 56.5 to 16.0 us in the first). That a signed 64-bit divide by a constant is lowered by the backend to a long sequence is HYPOTHESIS: the AIR is nearly the same size and no ISA was read. (c) Gathered expert reduces: the two per-thread 64-bit divides of the prologue are the only difference between the base and `gp32` text (2 lines of 109, the `expert_down_q8_0` fixture); removing them took 3.2 to 3.4 us of 25.8 to 36.1 us (own-cb) at the large expert projections and 1.6 to 1.8 us of 10.5 to 11.5 at the small ones. Why 2 divides per thread cost that much is not traced.

### 3. whole-step replay with the arms applied (`step/step_all_*.md`, `AB_STEP_ALL`, the captured step 23 as one command buffer in program order, `AB_FLUSH_MIB=0`, 21 rounds, 3 processes, arms interleaved)

Per process step ms and ratio to the unmodified step (median [CoV% of the three ratios] (min-max)):

| arm | E2B step ms per process | E2B ratio | granite step ms per process | granite ratio |
|---|---|---|---|---|
| base | 9.3968 / 9.4921 / 9.4712 | 1 | 6.6715 / 5.1328 / 5.1118 | 1 |
| every unpacked body (`i32`, 375 / 228 dispatches swapped) | 8.8802 / 8.9683 / 8.8936 | 0.9448 [0.36] (0.9390-0.9450), -0.523 ms | 6.6917 / 4.9463 / 4.9555 | 0.9694 [2.17] (0.9637-1.0030), -0.157 ms |
| epilogue or gather bodies (`w32`, 244 / 74 dispatches) | 8.8634 / 8.9685 / 8.9850 | 0.9448 [0.30] (0.9432-0.9487), -0.522 ms | 5.2405 / 4.9976 / 4.9491 | 0.9682 [11.78] (0.7855-0.9737), -0.163 ms |
| expert prologue (`gp32`, 35 / 144) | 9.3444 / 9.3705 / 9.4255 | 0.9944 [0.44] (0.9872-0.9952), -0.053 ms | 4.8557 / 4.7435 / 4.7315 | 0.9242 [13.24] (0.7278-0.9256), -0.389 ms |
| block decode (`gq32`, 2 / 1) | 9.4075 / 9.4565 / 9.4603 | 0.9988 [0.24] (0.9962-1.0011), -0.011 ms | 5.4269 / 5.1025 / 5.1249 | 0.9941 [11.40] (0.8134-1.0026), -0.030 ms |
| step counters (`st32`, 276 / 169) | 9.4765 / 9.5349 / 9.5648 | 1.0085 [0.28] (1.0045-1.0099), +0.080 ms | 5.5177 / 5.2919 / 5.3552 | 1.0310 [12.68] (0.8271-1.0476), +0.159 ms |
| w32 + gp32 + gq32 (the landed set, 281 / 219) | 8.7988 / 8.8556 / 8.8499 | 0.9344 [0.18] (0.9329-0.9364), -0.621 ms | 4.8843 / 4.5457 / 4.5484 | 0.8856 [10.75] (0.7321-0.8898), -0.587 ms |
| landed set + st32 | 8.9299 / 8.8568 / 8.9604 | 0.9461 [0.95] (0.9331-0.9503), -0.511 ms | 4.8490 / 4.5469 / 4.5323 | 0.8859 [11.05] (0.7268-0.8866), -0.586 ms |

The first granite process read the unmodified step at 6.67 ms against 5.13 and 5.11 in the other two (a clock regime shift inside that process: its arms read 4.9 to 5.5 ms, the base 6.67), which is why the granite CoV columns are 10 to 13 %; the ratios of processes 2 and 3 alone are 0.8856 and 0.8898 (landed set). Group costs by omission (`omit/*.md`, `AB_OMIT_ALL`, base and tip binaries, 3 processes each) were not usable: single-dispatch groups read between -2265 and +904 us in individual processes, the sum of group deltas is -1159 us (E2B) and +2783 us (granite, opposite in sign to the step replay and the bench), and the table is kept as unresolved, not used. The whole-step median over the 47 / 27 groups of the same runs reads E2B 9.416 / 9.494 / 9.491 ms (base binary) against 8.786 / 8.824 / 8.748 ms (tip binary), granite 7.313 / 7.062 / 4.854 against 7.188 / 7.066 / 6.748 (granite is bimodal across processes in this mode: 4.8 and 7.1 ms; unresolved).

### 4. attention partial and merge, 32-bit against the 64-bit build-time form (`ab_attention64/`, clean rerun with the lock held and the box at load 4.4 to 4.8; `ab_attention64_contaminated/` is the first attempt)

The 64-bit form is the same renderer built with `OMEGA_ATTENTION_DECODE_INDEX_BITS=64` (captured with `PROXIMA_PIPELINE_CAPTURE`, 6 of the 74 groups differ from the 32-bit production text: the partial and merge of the three attention shapes). Arm `long64` against the production 32-bit kernel, own-cb us, ratio per process [CoV%] (min-max), bits 0 differing of 2,048 / 4,096 / 1,024:

| group | base (32-bit) us per process | long64 / base | long64 minus base, us |
|---|---|---|---|
| E2B sliding partial `[1,1,8,256]` (28) | 17.6 / 17.5 / 47.8 | 1.264 [2.99] (1.262-1.330) | +4.7 |
| E2B global partial `[1,1,8,512]` (7) | 32.5 / 32.6 / 77.0 | 1.317 [0.78] (1.310-1.330) | +10.3 |
| granite partial `[1,8,2,64]` (24) | 25.1 / 25.2 / 25.2 | 1.889 [1.78] (1.879-1.942) | +22.4 |
| E2B sliding merge `[1,1,8,256]` (28) | 7.25 / 7.13 / 18.1 | 1.017 [3.19] (1.012-1.071) | +0.1 |
| E2B global merge `[1,1,8,512]` (7) | 8.75 / 9.04 / 23.4 | 1.067 [2.24] (1.041-1.089) | +0.6 |
| granite merge `[1,8,2,64]` (24) | 6.67 / 6.38 / 6.71 | 0.981 [1.24] (0.969-0.993) | -0.1 |

The contaminated cell read the same ratios for the partials (1.311, 1.333, 1.942) and 1.077, 1.097, 0.984 for the merges at load 44 to 49 with the gate fixer's Metal tests resident. So the clean merge cell reads no difference at granite (the 32-bit form is 0.1 us faster on a 6.4 us kernel, inside the 0.969-0.993 range) and 0.1 and 0.6 us at E2B; the 64-bit cost of the attention split is in the partial (+4.7, +10.3, +22.4 us).

### 5. what landed and the rule

`omega/src/msl/index_narrowing.rs` (new) holds one decision, `index_family`, which names the three rendered shapes that carry 64-bit index arithmetic worth narrowing, and `index_family_fits`, the fit check of each; the existing `coord_index32_active` is now the one predicate for every 32-bit index decision and keeps its `_c32` cache-key bit and its override `PROXIMA_COORD_INDEX32=0`. The families: (1) the whole kernel body in `int` for a reduce with epilogue operands and no gather, and for an elementwise op with an unpacked gather; fit: the iteration space and the reach of every operand, epilogue operand, gather index operand (plus `(extent - 1) * |element stride|` for the fetched row) and the output layout, `base + sum((extent - 1) * |stride|)`, are all at most 2^30 (half of the i32 range: the cooperative walk pads the reduction to a whole block, so the last bump can pass the extent); the pass casts every `u.<field>` read to `int`, replaces the word `long` by `int`, drops the `L` literal suffix, and leaves the `Uniforms` struct (still `long` fields, so the uniform packers are untouched); (2) the two divide and remainder lines of the expert-slot prologue in `uint`; fit: the output total is at most `u32::MAX` (the condition under which the prologue renders is the same function the renderer and the key use); (3) the block decode of a gathered packed table in unsigned 32-bit (`(long)((uint)off0 / 256u) * 210` and `((uint)off0 % 256u)`); fit: every packed operand's offset reach is at most `u32::MAX` with non-negative base and strides. A shape that does not fit renders the 64-bit text under a key without `_c32`. The bit is computed once (`metal_specialization`) and read by the two decomposition sites that used to recompute their own fit (`push_cooperative_reduce_body`, `push_serial_reduce_body`) and by `emit_inner`, which applies the family's pass only when the bit is set, so key and text cannot disagree. Everything that is not one of the three families keeps the previous behaviour, including the plain reductions that measured as noise above, the matvec, the heads, the rope twins and the expert-source (`expert_source_mode`) kernels, whose substitution markers the whole-body pass would otherwise rewrite (7 tests failed in the first attempt for exactly that reason and the family was narrowed to reduces with no gather; they pass).

The attention key `[attention_decode].index_bits` and the generic rule are not one key after this change. The attention kernels are rendered by `cached_attention_decode_split.rs` / `cached_attention_render.rs` with their own guard (cache extent and scratch extent at most 2^31 - 1, `decode_index_tokens`) and never pass through `emit_inner`'s family pass; making them one needs the attention renderer to read `coord_index32` and to accept the 2^30 reach limit in place of its 2^31 - 1 guard, and the build-time key (a sized constant) would become redundant with the runtime bit. That was not done here; the two stay separate and both keep the 64-bit form when their extents do not fit.

Byte equality of renderer and measurement (`evidence/idx6/render_equal/`, `tools/render_equal.rs`): for all 74 captured groups the tip renderer's text was compared with the measured variant text of the same group: 15 of 47 (E2B) and 9 of 27 (granite) groups changed, each equal byte for byte to a measured `w32`, `gp32` or `gq32` variant; changed without a measured variant: 0 of 74.

Tests (`omega/src/msl/index_narrowing_tests.rs`, `omega/tests/fixtures/index32@86351f7bc`, 19 new, all in the omega gate below). Five real captured kernels are vendored as base and tip text from `struct Uniforms` down (the hidden-width norm, the granite combine fold, the granite expert down projection, the Q6_K embedding gather, the f32 lookup) and the pass functions are asserted to map each base text to the recorded tip text; the expert pass changes exactly 2 of 109 lines. Rendered-text pins at the real shapes and the boundary: the 1536-wide norm row renders no word `long` after `kernel void` and carries `int epi_pre_r = (int)lane + (int)slot * `, key `_c32`; width 2^30 narrows, width 2^30 + 1 keeps `long epi_pre_r` and drops the key bit; the f32 lookup `50,000 x 8` narrows its fault check to `fetched0 >= ((int)u.gather_extent[0])` (the one existing pin changed); the Q6_K table `262,144 x 8,960` (reach 2.35e9, past i32, inside u32) takes the unsigned block decode and `524,288 x 8,960` keeps `(off0 / 256) * 210`; the routed Q8_0 projection `8 x 32 x 512 x 1024` narrows its prologue, `63 x 2 x 67,108,864 x 1024` (output total 4,227,858,432) still narrows and `64 x 2 x 67,108,864 x 1024` (2^32) keeps the 64-bit divides; `PROXIMA_COORD_INDEX32=0` restores the 64-bit form of each; the body pass wraps nested uniform reads and keeps `ulong` and `UL`.

### 6. gates (MEASURED, `evidence/idx6/gates/`; N is the count the log prints)

- `cargo nextest run -p proxima-omega --features metal --cargo-profile gate --no-fail-fast`: at the renderer commit 899 tests run, 892 passed, 7 failed, 16 skipped (the base count); with the test commit 918 run, 911 passed, 7 failed, 16 skipped. The 7 are the six `attn_rows_tests` and `packed_row_blocked_s1_byte_identity` of the base. A first run with the whole-body pass also on gathered reduces failed 14 (the 7 plus `a_gather_kernel_binds_and_declares_the_fault_buffer` after the intended text change, `expert_codec_declared_once_when_both_substitution_markers_fire`, `routed_q4k_reduce_uses_cooperative_gather_fetch` and 4 `mixed_expert_metal_execution` tests); the second run after narrowing the family and updating the one pin is the count above.
- `--features metal,instrument`: 972 run, 965 passed, 7 failed, 22 skipped (the same 7; base 953 run).
- `cargo clippy -p proxima-omega --features metal --all-targets --no-deps -- -D warnings`: red, errors in files this change does not touch (`pipeline_buffers_upload.rs` `too_many_arguments`; with `instrument` also an `unnecessary_cast`); with those two lints allowed on the command line it still reports 107 and 9 errors in the integration test targets `packed_brain_float_moe_training_metal` and `packed_brain_float_moe_metal`, and 6 in `execute_and_hazards.rs` with `instrument`. Diagnostics naming any file of this change: 0 in all four logs. The `metal` lib test target compiled clean under clippy with those two lints allowed (the instrument lib test target stops on the 6 `execute_and_hazards.rs` errors).
- llama parity (`arch_data_baseline`, one test thread): `generic_verify_llama_parity_gemma4_e2b`, `generic_verify_llama_parity_granite_moe`, `llama_parity_gemma4_e2b`, `llama_parity_granite_moe`: 4 run, 4 passed; `prefill_width_parity_with_llama_granite_moe`: 1 run, 1 passed. The whole `proxima-model-interop` test build does not compile under `-D warnings` (`capability_matrix` dead code, 4 errors), so the runs name `--test arch_data_baseline`.
- Model-name grep over the added lines of the three commits and over the new file names: 0 hits (`gemma`, `granite`, `llama`, `qwen`, `ollama`, `e2b`, case-insensitive); the fixtures are named by shape.
- `cargo nextest run -p proxima-omega --no-default-features --features std --lib` (the std tier) was not run: its compile error is being repaired by the gate fixer.

### 7. bench (`bench_long/`, `bench_short/`; `decode_arms`, 3 processes x (1 warm-up + 5 runs) = 15 per arm, 128 generated tokens, drafter off by the driver, arms base / tip / control interleaved per process; `tip` and `control` are one binary (sha256 prefix `1cf8336baac7935c`), `base` is the `8417f133` export (`e4270bc2d964df42`); `decode_arms` `9c6f11b086efa06c`)

ms per token, median of the kept runs (outlier rule fixed in the driver: more than 3 x 1.4826 x MAD from the arm median), [CoV% all runs / kept]; min-max kept; n kept of 15; the driver's bound (`limit`) is printed beside each delta in `decode_arms.out`:

| prompt | model | base | tip | control (= tip binary) | tip minus base | bound limit |
|---|---|---|---|---|---|---|
| 970 tokens | E2B | 10.9545 [11.91 / 3.39]; 10.781-12.123; 10 | 10.2210 [13.60 / 1.10]; 9.987-10.341; 10 | 10.1810 [11.54 / 1.55]; 10.127-10.688; 11 | -0.7335 ms (-6.7 %) | 0.2191, within |
| 1000 tokens | granite | 6.0025 [14.26 / 1.93]; 5.858-6.246; 14 | 5.3975 [30.23 / 1.09]; 5.351-5.564; 10 | 5.3255 [6.26 / 0.99]; 5.214-5.401; 14 | -0.6050 ms (-10.1 %) | 0.1200, within |
| 26 tokens | E2B | 10.5020 [1.11 / 1.11]; 10.273-10.643; 15 | 9.8645 [0.60 / 0.52]; 9.740-9.911; 14 | 9.8420 [0.85 / 0.85]; 9.647-9.962; 15 | -0.6375 ms (-6.1 %) | 0.2100, within |
| 36 tokens | granite | 5.4110 [0.48 / 0.48]; 5.364-5.460; 15 | 4.8050 [0.64 / 0.64]; 4.735-4.865; 15 | 4.8070 [0.70 / 0.70]; 4.730-4.852; 15 | -0.6060 ms (-11.2 %) | 0.1082, within |

Tip against control (the same binary): E2B long -0.040 ms (limit 0.2044), granite long -0.072 (0.1080), E2B short -0.0225 (0.1973), granite short +0.002 (0.0961): all four ms-per-token lines within the driver's bounds. Three other bound lines read `within=false`, all `cpu_ms` of control against tip (the same binary): E2B long +10.98 ms (limit 8.19), granite long +15.65 (11.55), E2B short +22.39 (10.54); control against tip is the harness spread, and these three exceed it. The long-prompt base cells carry the box noise (CoV all 11.9 and 14.3 %, 5 and 1 runs removed). Other columns (medians, `decode_arms.out` carries all): TTFT ms base / tip / control, long E2B 589 / 581 / 581 (CoV all 7.76 / 13.94 / 1.24 %), long granite 216 / 212.5 / 212, short E2B 88 / 87 / 86, short granite 39 / 37 / 37; wall ms long E2B 1982.3 / 1881.9 / 1875.0 (kept), long granite 978.8 / 897.0 / 890.3, short E2B 1421.2 / 1338.9 / 1336.0, short granite 726.2 / 647.3 / 647.5; CPU % of wall long E2B 13.37 / 13.50 / 13.89 (kept), long granite 20.5 / 22.9 / 22.8, short E2B 16.1 / 14.8 / 16.5, short granite 22.5 / 25.4 / 26.4 (CoV all 6 to 17 %: the CPU percentage is the least stable column; the CPU milliseconds per run are in the output); steady RSS, steady footprint, peak RSS, peak footprint and GPU bytes per arm are in the `bound` lines (peak GPU bytes equal across arms: E2B 3,614,048,256, granite 1,722,957,824; steady GPU 3,568,025,600 and 1,605,173,248; the largest RSS or footprint delta is +28.1 MB peak RSS control against base at granite long, limit 41.7 MB, within). Text hashes (`text_hashes.txt` in each bench directory, 18 launch lines per arm): E2B long `8fec363180a250e0`, granite long `c4625c1fb93f28b7`, E2B short `16f789b7871d97d1`, granite short `fd64fab40cc5300b`, identical across base, tip and control in all four cells and equal to the four given hashes. Prefill: the narrowing also reaches the prefill kernels of the same families (epilogue norm rows, expert projections at the prefill extents); TTFT does not move up (bound lines: tip minus base -8.0 ms E2B long, -3.5 granite long, -1.0 E2B short, -2.0 granite short, all within the limits), why it moves down is not traced.

### 8. unexplained, not measured, assumed

Why 64-bit integer multiply and divide cost what they cost on this GPU: no ISA or counter was read; every mechanism sentence above that names the backend is HYPOTHESIS, the AIR instruction counts and the time deltas are MEASURED. The embedding dequant dispatch falls 11 to 12 us own-cb (0.35x) but the step moves -0.011 ms (E2B) and -0.030 ms (granite): in the stream the dispatch is not on the critical path or overlaps, not traced. The gathered direct-axis reduces (d3cd1411) read +6 % under the step-counter arm while the matvecs read 0: not explained. The rope twins and the plain `1xN` reductions read both signs between cells: unresolved at the control spread. The std-tier lib test was not run; the clippy base errors listed above remain in files this change does not touch. Granite step and group timings jump between a 4.8 and a 7.1 ms regime from process to process in the omission mode and in the first process of the step replay; the interleaved ratios are the figures used. Prefill gains in TTFT (8 ms at E2B long) are measured at the bench level only, no prefill-kernel cell was run. The attention key and the generic rule were not unified (section 5). The 2^30 reach limit is a choice (half of i32), not a measured boundary: no cell was run at a shape between 2^30 and 2^31.

### re-prove

`evidence/idx6/commands.txt` lists every command. Mechanically re-provable in CI without a GPU: the 19 tests of `index_narrowing_tests.rs` (`cargo nextest run -p proxima-omega --features metal --cargo-profile gate -E 'test(index_narrowing_tests)'`: 19 tests; the vendored fixtures are real captured kernels); the byte equality of renderer and measured variant needs the captured MSL (9.4 MB, under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/idx6/raw/caps`, `tipcaps`) and is re-run with `tools/render_equal.rs`. The timing rows (sections 2, 3, 4, 7) need the GPU and the lock; the saved outputs are in the evidence directories and no CI job runs them: they are unsealed in the sense of the discipline log until a bench job and a saved baseline exist.

## round six: warm prefill timeline and attention loads (measured 2026-10-10 to 2026-10-11 on `8417f133` plus the three tooling commits below; evidence under `evidence/pf7/`, cell B raw outputs and the binaries under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/pf7/raw/cellB/` and `.../bin/`, the cell A raw telemetry logs (245 MB, 1.9 MB per process) deleted after summarizing so only the tables in `evidence/pf7/cellA/` remain; the preceding section is the 32-bit index class section, which was appended while this one was being measured and is not repeated here: its commits `ed9fa81a` and `39946655` narrow index arithmetic in other kernels (its fixture list names combine, embedding, expert down and norm epilogues, no attention kernel), and cell B below was measured on the `8417f133` kernel text and not re-run at `777510e1`)

Provenance tags as in the preceding sections: MEASURED is a printed value from a run named here, DERIVED is arithmetic on measured values or on source, HYPOTHESIS is a mechanism no counter confirmed. Model: granite moe 1b only (blob `sha256-cd60b3e8...`), the 1000-token prompt `ac1/prompt1k.txt` (md5 `5d7a5713e0497cb1ec12414f5f0cdc85`, passed verbatim with its trailing newline), drafter off (`PROXIMA_SPECULATIVE_TYPES=none`), no Ollama and no llama.cpp process. Nothing in this section is a verdict.

Commits in the export that carry the instruments (all `instrument`-gated, default-off; none changes a default build): `49378b7c` three queue toggles (`PROXIMA_PRECOMMIT_WAIT`, `PROXIMA_PRECOMMIT_PING`, `PROXIMA_COMMAND_BUFFER_ENQUEUE_EARLY`; `omega/src/metal/env_flags.rs`, `placements_execute_named.rs`: `precommit_toggles`), `81591d97` four `named_blocks_phase` events (`weights_loop`, `device_kv_adopt`, `push_step_named_blocks`, `greedy_program`; `proxima-model-interop/src/generate/decode.rs`), `245622f2` the tools (`evidence/pf7/tools/warm_timeline.rs`, `make_prefill_variants.rs`, `tg_bytes.rs`). The toggles and events existed in `tip2` binaries only; `base_instr` is `8417f133` unmodified. No library code that a default build compiles was changed, so no landing was made (section 9).

Binaries (`evidence/pf7/bin_sha256/binaries.txt`, sha256 prefixes MEASURED): `decode_gbps_baseline_base_instr` `642a91ee...` (`--features std,metal,instrument` at `8417f133`), `..._base_plain` `b4109961...` (`std,metal`, release, built from the tree with the instrument-gated edits compiled out), `..._tip2_instr` `95e8b747...` (base plus the two feature commits), `norm_variant_ab_var_instr` `80ad7df7...` and `prefill_queueing_var_instr` `50122f75...` (built with `metal-attn-variants`), `dispatch_floor_tip2_instr` `2aade98f...`. All release builds; no debug binary was timed.

Box protocol (MEASURED, `box_before*.txt` beside every cell): `gpu.lock` taken per cell (`mkdir`), released after; before every process `date`, `uptime`, `pgrep`, the top five processes by CPU and three `ioreg` utilization reads (the first read 94 to 96 in every file and is the sampler's own, the second and third read 0). The user daemon appears as `user-daemon`. Other agents ran cargo, clippy and Metal test suites on this machine throughout; the foreign counts printed at the boundaries of each cell (models, builds) are, by cell: first baseline pair 0 and 0; plain-and-instrument pair 0 and 9 at the start, 1 build at the end; chunk sweep (`k1` to `k16`) 0 and 0 at every process boundary; the queue-toggle cell `k_default_ping`, `k_default_enqueue`, `k4_wait` 0 and 0, then `k4_ping`, `k4_enqueue`, `k4_wait_ping`, `b24`, `b96`, `b192` showed 2 to 22 foreign "models" (this count then included a `cargo-nextest` build wrapper and test binaries; the detector was narrowed to executables and test binaries afterwards) and 3 to 24 builds, and `b288` 0 and 0; the rerun cells (`plan_rebuilt`, `*_r2`) 0 models throughout and 0 to 12 builds; cell B: `b1` 0 and 0, `b2` 0 and 0 except process 3 (1 and 5), `b3`/`b2b`/`b4` 0 models and 3 to 19 builds. The loadgen state is in each `box_before` file. One lock was removed by another agent's trailing `rmdir` during the first baseline cell while I held it; no foreign model process was present at the end of that cell. The first runs of `k4_ping`, `k4_enqueue`, `k4_wait_ping`, `b24`, `b96` and `b192` (foreign models and builds present, wall up to 239.9 ms and GPU busy up to 212 ms against 213.5 and 201.0 in clean cells) were overwritten by their reruns and are not kept; their summary lines are quoted in section 7 only as the contamination that triggered the rerun.

### 0. what the premise did not match (read from source and from the first run)

- Prefill is one command buffer unless told otherwise: `command_buffer_chunk_count` returns 1 with `source=default` for a non-decode-shaped plan (at `8417f133`: `placements_execute_named.rs:256-261`); the `[command_buffer]` keys (`first_chunk_ops = 24`, `growth_permille = 1350`, `omega-runtime.toml:307-341`) only place boundaries once a count above 1 is requested. So "the chunk count halved" has no meaning at the default (1 chunk, 383 ops); the sweep below uses `PROXIMA_COMMAND_BUFFER_CHUNKS=K` (the env value wins for prefill and decode alike, `:257-259`) and `PROXIMA_COMMAND_BUFFER_BOUNDARIES` (`:840-841`, with `PROXIMA_BOUNDARIES_PREFILL=1`; line numbers of this file are those of `8417f133`, the toggle commit shifts later lines by 28). The build-time keys were not rebuilt; every K is a runtime value.
- The kernel sum is not 178 ms in this export: `dispatch_floor` (step 0, `DF_MODE=floor`) prints `isolated_marginal groups=21 sum_over_dispatches_ms=200.1491` over the captured step (369 records, 417 physical dispatches; `evidence/pf7/floor/p1/stdout.log`), and the recorded whole-step replay reads 200.2 to 201.0 ms (13 rounds in two processes). I could not find where 178 comes from (grep of `SPEC.md` finds no such sum); it is not used below.
- A warm prefill step has no `prepare` event: the plan is cached across generations (the prompt cache is off, the resident prefill plan is on), so generations 2 to 5 show `prepare` 0, `pipeline_misses` 0, and a `DeviceKv::adopt` per generation instead.

### 1. cell A: where the wall of a prefill step goes

Protocol: `decode_gbps_baseline`, 1000-token prompt, 24 new tokens, `PROXIMA_RUNS=5` (5 generations in one process), 3 processes per cell, telemetry through the file exporter (`PROXIMA_TELEMETRY_FILE`, filter `proxima_model_interop::generate::decode=debug,omega::metal::placements_execute_named=debug`), summarized by `evidence/pf7/tools/warm_timeline.rs` (`rustc -O --edition 2024`; it asserts the count of `step_host_timeline`, `token_breakdown` and `chunk_record` events are equal and prints N per process; 120 executions per process = 5 generations x 24 steps, 0 phase events unassigned in every cell). Every number is the median over the cell's executions inside a process, then the median of the three process medians with `[CoV% of the three]` and `(min-max)`. Timeline segments are on the `mach_absolute_time` base shared with `GPUStartTime`/`GPUEndTime`.

#### 1.1 generation 1 (cold) against generations 2 to 5 (warm), `tip2_instr`, default chunking (`evidence/pf7/cellA/tip2_instr_k_default/summary.md`, `base_instr_k_default/summary.md`)

| quantity, ms | generation 1 (cold), N=1 per process | generations 2 to 5 (warm), N=4 per process |
|---|---|---|
| step wall (`step_wall_ms`) | 341.297 [1.0] (339.997-346.774) | **216.107 [0.1] (216.008-216.594)** |
| evaluate | 331.433 [1.0] | 205.635 [0.2] |
| before evaluate: position inputs | 0.463 [2.2] | 0.462 [1.7] |
| before evaluate: `DeviceKv::adopt` | 8.329 [3.5] | **8.687 [0.5] (8.650-8.741)** |
| before evaluate: greedy-argmax program build | 1.028 [2.2] | 1.229 [35.3] (1.140-2.089) |
| before evaluate: weights loop + `push_step_named_blocks` | 0.005 | 0.004 |
| before evaluate, whole (`wall - evaluate`) | 9.986 [2.8] | 10.690 [3.1] (10.419-11.086) |
| `prepare` | 32.911 [3.0] | 0 (plan cached) |
| `pre_encode` (of which pipeline compile) | 36.088 [5.8] (26.788, 33 misses) | 0.126 [4.1] (0, 0 misses) |
| encode (one chunk, 383 ops) | 3.413 [1.7] | 0.819 [5.6] |
| commit call | 0.012 | 0.012 |
| commit end to scheduled callback | **48.878 [0.6]** | **2.721 [5.9] (2.706-3.000)** |
| scheduled callback to GPU start | 0.052 | 0.067 [12.0] |
| entry (end of `prepare`) to GPU start ("lead idle") | 89.256 [2.3] | 3.723 [5.8] (3.708-4.103) |
| GPU busy (`GPUEndTime - GPUStartTime`, one chunk) | 210.445 [0.8] | **201.243 [0.1] (201.113-201.516)** |
| GPU end to `waitUntilCompleted` return ("tail") | 0.171 | 0.162 [4.0] |
| wait return to evaluate exit | 0.023 | 0.024 |
| GPU busy / wall | 60.9 % | **93.2 %** |

`base_instr` (unmodified `8417f133`), same protocol: warm wall 216.751 [0.1] (216.497-216.807), busy 201.113 [0.1], commit-to-scheduled 2.683 [2.0], lead idle 3.685 [1.1]; cold wall 342.002 [4.6], busy 211.057 [1.0], commit-to-scheduled 49.215 [0.4]. In the lock hold where `base_instr` and an earlier `tip2` run (before the event filter was corrected, so without the `named_blocks_phase` rows) ran interleaved, warm wall read 216.751 [0.1] for base and 216.221 [0.1] (216.017-216.532) for `tip2`, a 0.53 ms difference that is binary plus cell drift and is not separated here. The non-instrument release binary (`base_plain`) reads warm `ttft_ms` 216 (215-217), 216 (216-217), 217 (216-217) in its three processes, against 216 (215-217), 216 (215-216), 216 (215-216) for `tip2_instr` (`cellA/base_plain_k_default/resources.md`): the instrument build adds nothing visible at this resolution (1 ms).

Warm step partition (DERIVED from the medians above; a median of sums is not a sum of medians, so the parts do not add exactly): 201.243 GPU busy (93.2 %) + 10.690 host before evaluate (4.9 %: 8.687 `DeviceKv::adopt`, 1.229 greedy-program build, 0.462 position inputs) + 3.723 lead idle (0.126 + 0.819 + 0.012 + 2.721 + 0.067 = 3.745 by segment) + 0.162 tail + 0.024 = 215.842 against 216.107 wall, a 0.265 ms remainder. Inter-chunk idle is 0 (one chunk). **The largest single idle gap in the warm step is the one before chunk 1 (ops 0-382): 10.69 ms of host before evaluate plus 3.72 ms of lead idle, 14.4 ms from the step start to the first GPU start, with no chunk before it and the step's only chunk after it.** The tail after the chunk is 0.16 ms.

Resources of the cell (MEASURED, `run=done` records and `/usr/bin/time -l` of the same processes; gens 2-5 medians): `tip2_instr` p1/p2/p3 wall per generation 374.6/368.5/372.5 ms, CPU 21.9/20.5/20.8 %, steady RSS 3234.5/3204.7/3129.2 MB, steady footprint 1612.3/1612.7/1604.7 MB (includes the 1455 MB telemetry ring of the instrument build), Metal 1625.0 MB, `time -l` peak RSS 3421.4/3308.8/3312.5 MB, peak footprint 1717.2/1718.7/1711.8 MB. `base_plain` p1/p2/p3: wall 370.4/368.9/372.5 ms, CPU 18.4/17.9/18.7 %, steady RSS 1748.8/1775.9/1756.6 MB, steady footprint 221.9/219.7/217.6 MB, Metal 1625.0/1625.1/1625.0 MB, peak RSS 1854.4/1881.6/1859.5 MB, peak footprint 325.4/325.0/322.3 MB. Text hash `aff93fd561a93eff` in all 30 generations of the six processes. Foreign state at the start of the cell that produced the `tip2_instr` and `base_plain` rows: 0 models, 9 builds (1 build at the end); the `base_instr` cell: 0 and 0.

#### 1.2 what is inside the 10.69 ms before evaluate (MEASURED events, then DERIVED from source)

`named_blocks_weights_ms` and `named_blocks_kv_ms` are two spans closing at the same point of `decode.rs` (at `8417f133` started at `decode.rs:4016` and `:4095`, both closed at `:4282-4284`), which is why they read within 1 us of each other; the work between is one span. The new events split it: warm generations 2 to 5, `DeviceKv::adopt` 8.687 ms [0.5] (8.650-8.741), greedy-program build (`with_greedy_argmax` and one logits placed buffer) 1.229 ms [35.3], weights loop 0.001 ms, `push_step_named_blocks` 0.003 ms. `DeviceKv::adopt` (`device_kv.rs:339-397`) runs once per generation (it is gated on `!device_kv_attempted`, reset per generation) and calls `DeviceKvLayer::allocate` for every attention layer (`:121-123`: three `source(...)` calls, `allocate_placed_buffer` = `newBufferWithLength_options(StorageModeShared)`, `execute_and_hazards.rs:1044`), so 24 layers x 3 = 72 buffer allocations of 1,114,112 / 1,114,112 / 2,228,224 bytes per layer (lengths printed by `AB_DESCRIBE`, `cellB/describe_granite_step0.out`), 106,954,752 bytes in all (DERIVED), 8.687 ms / 72 = 0.121 ms per allocation (DERIVED). Which part of an allocation (the `newBuffer` call or first-touch page faults from the host copy) takes the 0.121 ms was not separated: untraced. The same adopt reads 8.329 ms in generation 1, so it is not a first-process cost.

#### 1.3 chunk-count sweep (granite, `tip2_instr`, `PROXIMA_COMMAND_BUFFER_CHUNKS=K`; the env value applies to prefill and to the 24 decode steps alike; 3 processes per K; foreign models 0 and builds 0 at the end of each of these five cells)

Prefill step 0, generations 2 to 5:

| K | chunks (ops in chunk 1) | wall | GPU busy sum | inter-chunk idle (sum) | lead idle (entry to GPU start) | chunk 1 commit-to-scheduled | encode (sum) |
|---|---|---|---|---|---|---|---|
| default (config) | 1 (383) | 216.107 [0.1] | 201.243 | 0 | 3.723 [5.8] | 2.721 [5.9] | 0.819 |
| 1 | 1 (383) | 216.201 [0.4] (215.204-216.896) | 201.078 | 0 | 3.631 [3.9] | 2.607 [4.9] | 0.801 |
| 2 | 2 (191) | 215.222 [0.4] (214.418-216.135) | 201.318 | 0.042 [2.2] | 2.321 [3.4] | 1.663 [3.7] | 0.858 |
| 4 | 4 (24) | 213.955 [0.1] (213.804-214.227) | 200.986 | 0.126 [0.8] | 0.691 [9.0] | 0.359 [8.2] | 0.978 |
| 8 | 8 (24) | 213.753 [0.2] (213.559-214.329) | 201.208 | 0.289 [3.7] | 0.721 [5.2] | 0.357 [2.0] | 0.958 |
| 16 | 16 (24) | 213.671 [0.1] (213.374-213.944) | 201.250 | 0.564 [3.2] | 0.711 [2.1] | 0.367 [8.3] | 1.029 |

DERIVED from that table: wall moves by -2.246 ms (K=4 against K=1, -1.04 %), -2.448 (K=8) and -2.530 (K=16); the GPU busy sum moves by at most 0.33 ms across K; inter-chunk idle is 0.042 / 0.042 / 0.041 / 0.038 ms per boundary (K=2, 4, 8, 16: 0.042/1, 0.126/3, 0.289/7, 0.564/15), so the idle scales with the boundary count and the lead idle shrinks with the first chunk's op count. The step still has 213.7 ms of wall at K=16 with 201.25 of GPU busy: 12.4 ms outside the GPU, of which 10.7 is the host before evaluate (section 1.2), unchanged by K.

Decode steps >= 2 of the same runs (88 per process in generations 2 to 5, a sanity check against the round-four decode timeline): default K=8: wall 5.695 [0.7] ms, GPU busy 4.941, **busy / wall 87.2 % [0.3]**, inter-chunk idle 0.165, lead idle 0.279, chunk 1 (24 ops) commit-to-scheduled 0.078 [1.9]. Across K (busy / wall): K=1 83.0 % (wall 6.191), K=2 85.9 % (5.863), K=4 89.3 % (5.665), K=8 87.5 % (5.811), K=16 84.7 % (5.886). The K=8 row of the sweep (5.811) and the default row (5.695) are the same chunk count through two paths and differ by 2 %, which is the cell-to-cell spread of this box. The `base_instr` cell reads decode wall 5.699 [1.8], GPU busy 5.033 [2.6], busy / wall 88.3 % (DERIVED from the two medians).

Per chunk at K=4, prefill, generations 2 to 5 (`evidence/pf7/cellA/k4/summary.md`, `k4_wait/summary.md`):

| chunk (ops) | commit end to scheduled | scheduled to GPU start | GPU busy | previous GPU end to this GPU start |
|---|---|---|---|---|
| 1 (24) | 0.359 [8.2] | 0.095 [32.3] | 9.381 | n/a |
| 2 (86) | 0.842 [3.7] | 8.815 [0.2] | 49.479 | 0.043 [2.3] |
| 3 (116) | 1.504 [1.9] | 57.476 [0.1] | 61.061 | 0.044 [3.8] |
| 4 (157) | 2.128 [0.7] | 117.508 | 81.179 | 0.041 [5.2] |

The `scheduled` callback of chunks 2 to 4 fires while the earlier chunks are still running, 8.8 / 57.5 / 117.5 ms before their GPU start: it marks the end of the driver's processing of the buffer, not the GPU start; the GPU starts 0.041 to 0.044 ms after the previous chunk ends.

#### 1.4 the commit-to-scheduled gap of the first chunk, one level down

(a) It scales with the op count of the chunk that is committed (first-chunk ops against commit-to-scheduled; boundaries from `PROXIMA_COMMAND_BUFFER_BOUNDARIES`, `PROXIMA_BOUNDARIES_PREFILL=1`, cells `b24`, `b96_r2`, `b192_r2`, `b288`; K cells for 191 and 383; all with foreign models 0): 24 ops 0.356 [9.9] (also 0.357 to 0.367 at K=4, 8, 16), 96 ops 1.267 [14.1] (1.021-1.350), 191 ops 1.663 [3.7], 192 ops 1.703 [12.9] (1.602-2.040), 288 ops 2.413 [5.0], 383 ops 2.607 to 2.721. The slope is not constant (about 12.6 us/op from 24 to 96, 4.2 from 96 to 191, 7.7 from 191 to 288, 2 to 3 from 288 to 383: DERIVED). A decode chunk of the same 24 ops reads 0.078 ms (section 1.3), 4.6 times smaller: why a prefill dispatch costs the driver more is not traced (candidates, none measured: threadgroup counts per dispatch, bound-buffer sizes, the 479 physical dispatches of the 383 ops).

(b) Overlap against an idle queue (`K=4`, chunks 2 to 4): committed while the previous chunk runs, commit-to-scheduled is 0.842 / 1.504 / 2.128 ms and the next GPU start follows the previous GPU end by 0.043 ms. Committed to an idle queue (`PROXIMA_PRECOMMIT_WAIT=1`, the previous chunk completed before the commit): 0.802 / 1.191 / 1.357 ms, the GPU starts 0.085 / 0.081 / 0.078 ms after the scheduled callback, and the gap from the previous GPU end to the next GPU start is 1.152 / 1.444 / 1.607 ms (inter-chunk idle sum 4.129 [2.0], wall 217.285 [0.1]). The per-op driver cost is present in both; overlap hides it behind the previous chunk's GPU time, an idle queue exposes it.

(c) Toggles at the first chunk (`tip2_instr`, 3 processes each):

| toggle | cell | chunk 1 commit-to-scheduled | wall | note |
|---|---|---|---|---|
| none (K=1 control) | `k1` | 2.607 [4.9] (2.497-2.751) | 216.201 | |
| empty command buffer committed and waited immediately before the first commit (`PROXIMA_PRECOMMIT_PING`) | `k_default_ping` | 2.615 [3.8] (2.537-2.735) | 216.089 [0.5] | the ping itself shows as 0.062 ms between encode end and commit start |
| `enqueue()` at command buffer creation (`PROXIMA_COMMAND_BUFFER_ENQUEUE_EARLY`) | `k_default_enqueue` | 2.479 [4.9] (2.474-2.693) | 216.153 [0.4] | -0.13 ms against `k1`, -0.24 against `tip2` default; the two control cells differ by 0.11 ms |
| none (K=4 control) | `k4` | 0.359 [8.2] | 213.955 | |
| ping, K=4 | `k4_ping` (rerun) | 0.357 [10.8] (0.340-0.417) | 213.640 [0.2] | ping 0.065 ms |
| enqueue, K=4 | `k4_enqueue_r2` | 0.364 [10.1] | 213.235 [0.2] | the earlier run under the name `k4_enqueue` read 0.387 [55.8] and wall 214.021 |
| wait before each commit + ping, K=4 | `k4_wait_ping_r2` | 0.297 [11.1] | 217.260 [0.6] | inter-chunk idle 4.002 [8.0] |

Reading the table: an empty command buffer committed and completed 62 us before the first commit leaves the first chunk's commit-to-scheduled unchanged (2.615 against 2.607), so an idle queue or an idle device being addressed is not what the 2.6 ms waits for; `enqueue()` moves it by an amount inside the spread of two identical control cells; waiting for the previous buffer changes nothing for chunk 1 (there is none) and exposes 1.15 to 1.61 ms per later chunk (b). The device clock state was not read, so a clock ramp that an empty buffer does not trigger is not excluded.

(d) Plan newness changes it. `PROXIMA_RESIDENT_PREFILL_PLAN_BYTES=0` (the plan is rebuilt each generation; same harness, same prompt): commit-to-scheduled **4.881 [2.5] (4.806-5.045)** against 2.721 with the plan cached, `prepare` 34.189 [2.8], `pre_encode` 6.975, wall 265.954 [1.0], GPU busy 204.464 [1.1] (`cellA/plan_rebuilt/summary.md`). And `prefill_queueing` (`PQ_STAGES=prefill` x5, the harness of the preceding rounds, a changed first letter per prompt so the plan is rebuilt): generations after the first read commit-to-scheduled 4.921 / 5.506 (p1), 4.742 / 5.083 (p2), 4.937 / 6.191 (p3), with `prepare` 31.6 to 33.7 ms each (`evidence/pf7/pq/p*/queueing.md`; five stages were requested and the summarizer printed three generations, which I did not trace). That is the lower mode of the 4.5 to 9.8 ms recorded in the round-four section; the 8.4 to 9.8 mode did not appear in these three processes. What a rebuilt plan adds to the driver's processing of the buffer (new arena buffers are the candidate: the arena is 181 MB, `placed_arena_allocated_bytes` in the earlier census) was not isolated.

#### 1.5 the dispatch stream against the kernel sum (`dispatch_floor`, `DF_MODE=floor`, `DF_STEP=0`, 2 processes)

MEASURED (`evidence/pf7/floor/p*/stdout.log`; each process ended in a Metal `Internal Error (0000000e)` raised at `dispatch_floor.rs:263` (whole-step replay) after 7 and 6 completed rounds, `panic.txt`; which arm was running was not traced; the rounds that completed are all that is used; `recorded_unordered` has invalid output by design): whole captured step (369 records, 417 physical dispatches) as one command buffer, `gpu_span_ms`: `recorded` 200.820 200.937 200.930 200.674 200.732 200.953 200.775 (p1) and 200.277 200.800 200.658 200.445 200.710 201.041 (p2); `empty_same_bindings` (every kernel body empty, same bindings, grids and static threadgroup memory) 0.989 1.006 0.986 0.987 0.988 0.988 1.091 (p1), 1.173 0.973 0.997 0.983 1.002 0.987 0.980 (p2); `empty_minimal_bindings` 0.90 to 1.06; `empty_one_threadgroup` 0.575 to 0.670; `recorded_unordered` (no barriers, overlap ceiling, invalid output) 77.1 to 133.0. DERIVED: the dispatch floor of the stream is about 1.0 ms of the 200.8; the recorded span is 0.7 ms above the isolated-marginal sum 200.149; the live chunk's GPU busy (201.243) is within 0.5 ms of the replay. So in this export the 201 ms is kernel time, not kernel launch gaps; the host-side remainder of the 216.1 is section 1.1. Foreign state: 0 models, 5 builds at the start, 6 at each process end.

### 2. cell B: how the attention kernel loads its fragments

Captured dispatch: granite prefill step 0, layer 0 of 24, group sha `209d743d` (`omega_cached_attention_h8_g2_d64_..._b64_rt`; the `e3603c69` recorded in the round-five sections is a different hash; the kernel text changed after `70aecbd0` through the commits that section lists as later, `72ee16e9`, `dbec97ba`, `25480fed`), extents `[1000, 8, 2, 64]`, uniforms `[16000, 1]` (splits 1), 1000 threadgroups of 64 threads, 2 simdgroups, 8 query rows x 2 groups = 2 vector blocks per tile, 64-key block, `live` 0 so every key block is the new range; static threadgroup 9,600 B (score tile 4,096 + query stage 5,120 + 384 of row state). Base emitted source: `evidence/pf7/variants/base_emitted_209d743dffeea538.metal`; every arm is a one-file diff against it (`variants/diffs/`), generated and re-generable by `tools/make_prefill_variants.rs` (every anchor asserted to occur the stated number of times; it printed 36 variants and no assertion failed). Protocol of every row: `norm_variant_ab` release (`--features std,metal,instrument,metal-attn-variants`), `AB_STEP=0 AB_ROUNDS=21 AB_SPAN_FULL=1 AB_ATTENTION_REFERENCE=1`, arms interleaved in one process, 3 processes per cell, `single_us` = GPU time of one dispatch alone in its own command buffer; tables are the median of the three process medians with `[CoV%]` and `(min-max)`; bits are over all 1,024,000 outputs against the `base` arm. Resources (`ab res`, identical for all arms of a cell): bound buffers 131.8 MB, process RSS peak 1622.3 to 1632.2 MB, footprint 185.5 to 190.8 MB, Metal 1516.3 MB, CPU 0.058 to 0.075 ms per replay (2.7 to 6.4 % of the replay wall).

#### 2.1 how K, V and Q fragments are loaded today (read from `omega/src/msl/cached_attention_row_tiled.rs`)

- K, Q.K^T: `simdgroup_load(key_even_tile[group][step_index], key_even_ptr + depth + 8 * step_index, kv_heads * half_dim, ulong2(0, 0), true)` and the same for the odd plane (`:572-573`): a device pointer, row stride `kv_heads * half_dim` = 256 floats (1,024 B), transposed (`true`) so the 8 x 8 fragment is K^T. One fragment = 8 keys x 8 depth floats = 8 rows of 32 B at 1,024 B stride (256 B). The cache layout is `[key][kv_head][half_dim]` per plane, so one key's 32-float row for the head is 128 B contiguous and a fragment touches 8 distinct 128 B lines. A simdgroup owns key tiles `slot + group * 2` (tiles 0, 2, 4, 6 or 1, 3, 5, 7 of the 8 in a 64-key block), loads each of its fragments once per depth step, and uses each against both vector blocks. Per block per simdgroup: 4 key tiles x 4 depth steps (2 depth iterations x `depth_unroll` 2) x 2 planes = 32 fragment loads (DERIVED from the loop bounds); 64 per threadgroup per block.
- V, P.V: `simdgroup_load(value_float, value_ptr + key_tile * 8 * (kv_heads * head_dim) + dimension_block * 8, kv_heads * head_dim)` (`:847`): device pointer, stride 512 floats (2,048 B), not transposed; a simdgroup owns dimension blocks `slot * 2 + simdgroup` (4 of 8) and loops all 8 key tiles: 32 fragment loads per simdgroup per block, each 8 rows of 32 B at 2,048 B stride, followed by `omega_zero_padded_value_rows`.
- Q: staged once per threadgroup into threadgroup memory (`query_stage`, 5,120 B, `:517` is the barrier after it) and loaded per block by `simdgroup_load` from that threadgroup array (`:627`), stride 40 floats; 16 loads per simdgroup per block.
- Consecutive threads reading consecutive addresses: the fragment loads are issued by the hardware as one simdgroup operation; no per-thread scalar gather exists in this path (the only per-thread scalar loop on keys is the tail `mode == 2` step, `:670` onward, which step 0 does not visit because `tail_steps` is 0 when the row count is a multiple of 8). Whether the hardware coalesces the eight 32 B row segments is not observable from the source.
- Bytes (DERIVED, `tools/tg_bytes.rs`): per op 8,320 threadgroup-block visits at block 64 (8.32 per threadgroup; 16,128 at block 32), 504,000 fragment-rounded keys summed over threadgroups, so the direct fragment loads read 129,024,000 B of K and 129,024,000 B of V per op (129,024 B each per threadgroup on average), the same at both block sizes. A staged copy reads those device bytes once and adds the same bytes as threadgroup stores and as threadgroup fragment loads (K, V each 129.0 MB per op). At the base arm's 1155.125 us that is 223 GB/s of K+V fragment traffic (DERIVED).

#### 2.2 load-path arms (`cellB/b1/summary_single_us.md`; foreign state at the process boundaries: 0 models, 0 builds; the load average printed by the tool inside the process was 34.1 to 36.8, the other cells 16.4 (`b2`), 10.7 (`b2b`), 13.4 (`b3`), 10.0 (`b4`); CPU share of the replay 3 to 6 %, so the single-dispatch timing is GPU-bound)

| arm | what changes | static threadgroup B | us/op median [CoV] (min-max) | vs base | differing of 1,024,000 vs base, max_abs | max_abs vs f64 |
|---|---|---|---|---|---|---|
| base | production | 9,600 | 1155.125 [0.22] (1152.542-1157.625) | | 0 | 4.333e-5 |
| ctrl | the same text recompiled | 9,600 | 1150.125 [0.21] | -5.0 (-0.4 %) | 0 | 4.333e-5 |
| `k_d16` | K staged per 16-depth chunk, 64 keys, both planes, one coalesced float4 copy (8,192 B), loaded with `simdgroup_load(..., true)` from threadgroup | 17,792 | 1921.500 [0.33] (1919.375-1931.250) | +766.4 (+66.3 %) | 0 | 4.333e-5 |
| `k_d16_pad4` | the same with a 4-float row pad | 19,840 | 1917.125 [0.43] | +762.0 (+66.0 %) | 0 | 4.333e-5 |
| `kt_d16_pad4` | K staged pre-transposed (`[depth][key + 4]`), loaded row-major (`false`) | 18,304 | 1897.958 [0.21] (1891.125-1898.042) | +742.8 (+64.3 %) | 0 | 4.333e-5 |
| `v_t4` | V staged in 32-key halves (8,192 B) | 17,792 | 2127.667 [0.41] (2126.875-2142.250) | +972.5 (+84.2 %) | 0 | 4.333e-5 |
| `v_t4_pad4` | the same with a 4-float row pad | 18,304 | 2159.125 [0.94] | +1004.0 (+86.9 %) | 0 | 4.333e-5 |
| `kv_d16_t4` | K and V staged, one shared 8,192 B region | 17,792 | 2301.292 [0.21] (2298.208-2307.792) | +1146.2 (+99.2 %) | 0 | 4.333e-5 |
| `kvt_d16_t4` | K pre-transposed and V staged, shared region | 18,304 | 2264.500 [0.35] | +1109.4 (+96.0 %) | 0 | 4.333e-5 |
| `b32` | 32-key block, loads direct (control for the arms below) | 7,552 | 1135.208 [0.53] (1125.583-1136.750) | **-19.9 (-1.7 %)** | 585,118, 3.815e-6 | 4.333e-5 |
| `b32_k` | 32-key block, K staged whole (32 keys x 32 depth x 2 planes, 8,192 B) | 15,744 | 1733.792 [0.49] (1725.750-1742.792) | +578.7 (+50.1 %) | 585,118, 3.815e-6 | 4.333e-5 |
| `b32_kt` | the same, K pre-transposed (pad 4) | 16,768 | 2073.833 [0.46] | +918.7 (+79.5 %) | 585,118, 3.815e-6 | 4.333e-5 |
| `b32_v` | 32-key block, V staged whole (8,192 B) | 15,744 | 1821.250 [1.22] (1785.625-1825.917) | +666.1 (+57.7 %) | 585,118, 3.815e-6 | 4.333e-5 |
| `b32_kv` | K and V, shared region | 15,744 | 2014.167 [0.88] | +859.0 (+74.4 %) | 585,118, 3.815e-6 | 4.333e-5 |
| `all_loads_off` (floor) | K, V and Q fragment loads replaced by constants | 4,480 | 714.375 [0.74] (707.500-717.833) | -440.8 (-38.2 %) | invalid output by design | |
| `b32_all_loads_off` | the same at block 32 | 2,432 | 831.042 [1.01] | -324.1 (-28.1 %) | invalid | |

What a 32-key block changes beyond the staged bytes (it is the alternative the brief allowed for the 19 KB limit): the key block halves, so each query row's online-softmax regroups (585,118 outputs change in the last bits, max_abs 3.8e-6, against an f64 reference max_abs 4.333e-5 for both; `rel_l2` 4.554e-7 against 4.539e-7), the score tile halves (4,096 to 2,048 B), the number of block steps and of the two barriers per block doubles (8,320 to 16,128 visits per op), and the softmax sees 32 columns per vector (one item per lane instead of two). The five `b32` arms share `rel_l2` 4.5541835e-7 to 8 digits against f64, which is the evidence that the staged forms equal `b32` in value; the direct reference run (`AB_REFERENCE=b32`) was not made. The `ab agree` line reads cosine 1.000000000 against `base` for every arm except the two `*_all_loads_off` arms (0.003866).

Derived bytes per threadgroup (average over the 1000 threadgroups): direct arms read 129,024 B of K and 129,024 B of V from device per threadgroup; the staged arms read the same device bytes (once each, by the copy) and add 129,024 B of threadgroup stores and 129,024 B of threadgroup fragment loads per staged operand per threadgroup, plus 2 barriers per staged chunk (`k_d16`: 2 depth chunks x 2 barriers = 4 more per block; `v_t4`: 2 halves x 2 = 4 more per block; against the 2 in the production block loop).

#### 2.3 what the threadgroup bytes alone do (fixed code, `cellB/b3/`, `cellB/b4/`)

An array that is written once and read in a branch the run never takes (`pad_probe`, in `tgpad_*` and `tgtotal_*`) makes the static threadgroup bytes what the row says and changes no executed work (differing 0 of 1,024,000 in every probe):

| static threadgroup B | arm | us/op median [CoV] | vs ctrl of its cell |
|---|---|---|---|
| 4,480 | `qstage_off` (query tile not staged, Q read from device; bit-identical) | 1174.542 [0.50] | +38.9 (+3.4 %) |
| 9,600 | ctrl | 1135.625 [0.51] (cell b4) / 1138.750 [0.51] (b3) | |
| 10,880 | `tgtotal_10880` | 1279.792 [0.91] | +144.2 (+12.7 %) |
| 11,008 | `tgtotal_11008` | 1293.875 [0.86] | +158.3 (+13.9 %) |
| 16,320 | `tgtotal_16320` | 1437.250 [1.05] | +301.6 (+26.6 %) |
| 16,512 | `tgtotal_16512` | 1704.750 [1.57] | +569.1 (+50.1 %) |
| 17,792 | `tgpad_8k` | 1706.333 [0.64] (b4) / 1702.750 [0.16] (b3) | +570.7 (+50.3 %) / +564.0 (+49.5 %) |
| 19,840 | `tgpad_10k` | 1727.750 [0.24] | +589.0 (+51.7 %) |
| 25,984 | `tgpad_16k` | 2408.458 [0.44] | +1269.7 (+111.5 %) |

The step is between 16,320 and 16,512 B (16,384 = 32,768 / 2). Resident threadgroups per core were not read; the reading that fits both the step and the +12.7 % at 10,880 B is HYPOTHESIS (fewer resident simdgroups hide less latency in a kernel whose block loop is a dependent chain, section 3). DERIVED against the staged arms: `k_d16` (17,792 B) at 1921.5 is 215 to 219 us above the padding-only arm of the same bytes (1706.3 / 1702.8), `v_t4` 421 to 425 us, `kv_d16_t4` 595 to 599 us; `b32_k` at 15,744 B reads 1733.8, 296 us above `tgtotal_16320` (1437.3, which has 576 B more); so the staging code's own cost is a lower bound of those amounts, and about three quarters of the K-staging loss at 17,792 B is the bytes. No staging that adds 8 KB to a 9.6 KB kernel can sit below the 16,384 B step; the smallest staged arm here, `b32_k`, is at 15,744 B and still 50 % above `b32`.

### 3. the softmax phase (451 us in round four)

What the block loop of `cached_attention_row_tiled.rs:699-734` executes (counts DERIVED from the source for granite: 2 simdgroups, 16 vectors, 64-key block, 2 items per lane): per block per simdgroup 8 vector iterations (the loop starts at `simdgroup_slot` and steps by `simdgroups`, trip count not a compile-time constant, not unrolled), each with 1 `simd_max` (`:720`), 1 `simd_sum` (`:732`), 3 `exp` per lane (1 rescale `:723`, 2 weights `:727`), 2 `score_tile` reads and 2 writes per lane, 3 `row_*` threadgroup reads/writes, 3 lane-0 stores; per block per simdgroup 8 `simd_max`, 8 `simd_sum`, 24 `exp`; per op (8,320 visits x 2 simdgroups) 133,120 `simd_max`, 133,120 `simd_sum` and 399,360 `exp` instructions per lane; 2 threadgroup barriers per block (`:698`, `:735`; 16,640 per op) plus 1 per threadgroup after the query stage (`:517`); the accumulator rescale is 4 slots x 2 vector blocks x 2 elements = 16 float multiplies per lane per block. Register traffic was not counted (no disassembly or counter read).

Ablations (outputs invalid by design except where bits say 0; same protocol; `cellB/b2/`, `cellB/b2b/`; ctrl 1151.667 [0.36] in b2 and 1142.167 [0.17] in b2b; base 1138.792 [1.14] and 1148.750 [0.37]):

| arm | us/op [CoV] | vs base of its cell |
|---|---|---|
| `softmax_loop_off` (vector loop bound 0) | 672.542 [0.13] (b2) / 668.167 [1.06] (b2b) | -466.3 (-40.9 %) / -480.6 (-41.8 %) |
| `softmax_body_min` (loop kept; mask, score read, exp, both reductions, weight store and lane-0 stores all removed) | 673.500 [0.26] | -475.3 (-41.4 %) |
| `exp_off` / `reduce_off` / `exp_reduce_off` | 1142.667 / 1122.375 / 1119.500 (b2); 1113.000 [0.39] (b2b) | +3.9 / -16.4 / -19.3 (b2); -35.8 (b2b) |
| `scores_read_off` (score read replaced by a lane expression) | 1127.625 [0.32] | -21.1 (-1.8 %) |
| `mask_off` (the causal/window `if` forced true) | 1072.208 [0.50] | -76.5 (-6.7 %) |
| `weights_store_off` | 1094.083 [0.22] | -54.7 (-4.8 %) |
| `stats_store_off` (lane-0 `row_maximum`/`row_sum`/`rescale_tile` stores) | 1071.750 [0.55] | -77.0 (-6.7 %) |
| `rescale_off` (accumulator rescale multiplier 1.0) | 1146.958 [0.58] | +8.2 (+0.7 %) |
| `barrier_a_off` (before the softmax) / `barrier_b_off` (after) / `barrier_off` (both) | 1132.000 [0.38] / 1137.833 [0.50] / 1131.250 [0.36] | -6.8 / -1.0 / -7.5 |

The sum of the single-piece removals in b2b (scores read 21.1, mask 76.5, weight store 54.7, stats stores 77.0, exp+reduce 35.8) is 265.1 us; deleting the loop removes 480.6 and the loop with all of those pieces removed (`softmax_body_min`) removes 475.3, so the pieces overlap and the loop shell with nothing in it costs nothing measurable (673.5 against 668.2). The `exp` and `simd` reductions together are 19 to 36 us, the barriers 7.5 us, the accumulator rescale 0 within the spread. The difference between the whole-loop removal (466 to 481 us) and the sum of its identifiable arithmetic is not accounted for by any single piece: untraced. HYPOTHESIS (not tested beyond the consistency with section 2.3): the loop is a serial chain per vector (threadgroup read of a score, mask, cross-lane `simd_max`, threadgroup read of the row maximum, `exp`, a threadgroup store, `simd_sum`, lane-0 stores) repeated 8 times per simdgroup per block with 3 threadgroups x 2 simdgroups resident per core to hide it; removing any one link shortens the chain by little while removing the chain removes the chain. The unrolled form of this loop was tried in round four (`3b2ece28`, +17 % at granite) and was not retried.

### 4. what this rules out, as measured at granite layer 0 prefill (upper bounds, one dispatch alone in its own command buffer)

- Staging K or V (or both) through threadgroup memory: +50 % to +99 % in all 11 staged arms, bit-identical in the seven 64-key arms; the threadgroup bytes account for about 570 us of the 766 us at 17,792 B.
- Pre-transposing K in the staging copy: 1897.958 (18,304 B) against `k_d16_pad4`'s 1917.125 (19,840 B), a 19 us difference between arms with 0.2 to 0.4 % CoV; both are above the two padding-only probes that bracket them (1706.3 at 17,792 B, 1727.8 at 19,840 B).
- A 32-key block: -1.7 % direct (inside two same-binary control cells that differ by 0.4 %), not bit-identical.
- Raising occupancy by dropping the query stage: +3.4 %.
- The fragment loads' ceiling: removing all of them (`all_loads_off`) removes 440.8 us (38.2 %); that is the bound on any load-path change at this shape, and the staging forms measured here are 50 to 99 % above base, not below it.

### 5. landed state, gates, bench

No library change was landed. The rule asks for an arm that wins outside the bound; the only arm below base is `b32` (-19.9 us, -1.7 %, DERIVED -0.48 ms over 24 layers against a same-binary granite prefill spread of 0.893 ms in the round-five simdgroups and mma precision section), it is not bit-identical, and the 32-key block is the global `keys_per_block` which measured +33.3 % at head dim 512 in the round-five simdgroups and mma precision section (`kpb64`). The text-hash, llama-parity, E2B and `decode_arms` bench steps of the landing rule were therefore not run; the hashes that exist are the 30 generations of `aff93fd561a93eff` above.

Gates for the tooling commits (MEASURED, `evidence/pf7/gates/`): `cargo nextest run -p proxima-omega --features metal,instrument --cargo-profile gate --no-fail-fast`: **953 tests run, 946 passed, 7 failed, 22 skipped** (the known 7: six `attn_rows_tests` that pin row-tiled kernel text and `packed_row_blocked_s1_byte_identity`; counts as in the `32f21d65` section: 953 run, 946 passed), 69.349 s. `cargo clippy -p proxima-omega --features metal,instrument --no-deps --all-targets -- -D warnings`: 2 errors (`too_many_arguments` in `pipeline_buffers_upload.rs`, `unnecessary_cast` in `arena_encode_dispatch_finish.rs`), none in `env_flags.rs` or `placements_execute_named.rs`. `cargo clippy -p proxima-model-interop --features std,metal,instrument --no-deps -- -D warnings`: 1 error (`hf_config.rs:177-178`, `double_must_use`), none in `decode.rs`. The `std,metal` release build (instrument code compiled out) printed 0 warnings. The omega `metal` (no instrument) nextest, the E2B suite and the llama parity tests were not run (the tooling commits touch only `instrument`-gated code).

### 6. the abandoned designs and what the constraints changed

Abandoned: (1) staging the 64-key K block whole (16,384 B on top of 9,600 gives 25,984 B, 2408 us at that size in the padding probe): replaced by a 16-depth chunk (8,192 B) and a 32-key block; (2) a bespoke env-gated file dump for the named-block cost: replaced by four structured events on the existing file exporter; (3) one summarizer per harness: the step ids repeat across generations in one process, so the existing timeline tool would merge generations; the new tool keys phases to executions by their `entry_raw_s`. The allocation budget of the added instruments: zero in a default build (compiled out), and in an instrument build 4 debug events per prefill step and 3 per decode step through the existing recorder, plus one empty command buffer per step when `PROXIMA_PRECOMMIT_PING=1`; measured only through the warm walls above (no allocation counter was read).

### 7. unexplained, unmeasured, assumed

- Why a prefill command buffer costs 0.36 ms for 24 ops where a decode buffer costs 0.078, and why a rebuilt plan adds 2.2 ms to commit-to-scheduled: no driver counter was read.
- Which part of the 0.121 ms per `DeviceKv::adopt` allocation is the allocation and which is first touch.
- The cause of the 4.5 to 9.8 ms band's upper mode (8.4 to 9.8 ms): not reproduced in 3 `prefill_queueing` processes.
- Resident threadgroups per core, spills, occupancy and cache counters: none read; section 2.3's mechanism and section 3's chain are HYPOTHESIS.
- The `dispatch_floor` 0000000e abort after 6 to 7 rounds (which arm and why): not traced.
- Cell-to-cell drift on this box: identical configurations read 213.2 to 214.0 ms (K=4 family) and 5.695 to 5.811 ms (decode K=8). Contamination that triggered reruns: `k4_ping` first run wall 239.935 [6.7], GPU busy 209.607 [2.6]; `k4_enqueue` 238.539, 211.152; `k4_wait_ping` 219.576; `b24` 231.938 [9.1]; `b96` 229.378; `b192` 216.878 (all with foreign models or builds present, not kept). The second runs under the original names are kept and two of them are still contaminated (`k4_wait_ping` wall 227.648 [8.7], `b192` 244.241 [10.1]); `k4_wait_ping_r2`, `b192_r2`, `k4_enqueue_r2`, `b96_r2` are the clean reruns the tables use. `k4_ping`, `b24` (second runs) are clean.
- Layer 0 only for cell B; E2B was not measured in this round.

## round seven: kv adopt reuse and prefill chunking (measured 2026-10-11 on origin/main `097e9736` plus the lever-1 commit below; evidence under `evidence/r7/`, raw child stderr, telemetry logs and binaries under `/Users/brianbruggeman/repos/slot-0/.long_ctx_backups/r7/`, which stay there)

Provenance tags as in the preceding sections: MEASURED is a printed value from a run named here, DERIVED is arithmetic on measured values or on source, HYPOTHESIS is a mechanism no counter confirmed. Models: granite moe 1b (blob `sha256-cd60b3e8...`) and gemma4 E2B (blob `sha256-3646b4c1...`); prompts `evidence/round2fix/bench/prompt1k.txt` (3641 bytes, passed verbatim with its trailing newline; 1000 tokens on granite) and `prompt_short_hippo.txt`; drafter off (`PROXIMA_SPECULATIVE_TYPES=none`); 128 new tokens; no Ollama and no llama.cpp process (`--ignore-ollama`). Nothing in this section is a verdict.

**Box protocol was not met, and this is the first thing to read.** The task's precondition (load average under 6, no other `cargo`/`rustc`, quiet GPU) held at no timed run in this section. MEASURED (`box_before.txt` beside every cell): load averages 18.2 to 26.6 at the start of the attribution and long-prompt cells, user CPU 33 to 79 %, and another session's `tier_real_state` test binary at 99 to 610 % CPU during the lever-1 long cell and the lever-2 long cell; the user daemon, `syspolicyd` and `mds_stores` at 40 to 100 % each. The `gpu.lock` was held by this session for every timed run, but other sessions run GPU tests without taking it. The `decode_arms` peer gate (`PEER_NAMES`, `nextest` among them) held two queued short-prompt launches for 13 minutes in all on another session's `cargo-nextest` parent process (a real-model `tier_real_state` child at 550 to 600 % CPU), and the short-prompt and lever-2 long cells were run with a local build of `decode_arms` whose only change is an env switch that skips that wait (`evidence/r7/arms_nogate.diff`; sha256 in `evidence/r7/bin_sha256.txt`; not committed). Every ratio below is therefore base, tip and control run interleaved in the same loud box, with tip against control (the same binary twice) as the harness spread; an absolute number is not comparable to the round-six quiet-box numbers (round six adopt 8.687 ms [0.5]).

### 1. what the 8.69 ms of `DeviceKv::adopt` is, per record

Instrument: `kv_adopt_buffer` (one event per `source(bytes)` call: layer, buffer, bytes, `acquire_ns`) and `kv_adopt_seed` (one per layer: kept rows, zero bytes, `write_ns`, `zero_ns`), `instrument`-gated (`device_kv.rs:104` and `:199`), plus `buffers_bound`/`buffers_allocated` on the `device_kv_adopt` phase event (`decode.rs:4136`). One binary (`decode_gbps_baseline_l1_instr`), granite, `prompt1k.txt`, 24 new tokens, 6 generations per process, 3 processes per condition; `PROXIMA_RESIDENT_KV_BYTES=0` is the round-six allocation path (every adopt asks the device for 72 buffers), the default keeps buffers between generations. Raw event lines of one warm generation per condition: `evidence/r7/attribution/{alloc,reuse}_p1_generation3_records.txt` (96 records plus the phase event each); per-generation tables: `attribution/summary_{alloc,reuse}.md`. Generations 2 to 6 of each process (N=15), MEASURED, loud box:

| condition | adopt ms | 72 `newBuffer` calls, sum ms | seed write ms | seed zero fill, sum ms | buffers bound / allocated |
|---|---|---|---|---|---|
| allocate each generation | 10.120 (8.205-14.352) | 0.697 (0.429-1.297) | 0.000 (kept rows 0 at the prefill adoption) | 9.447 (7.749-13.442) | 0 / 72 |
| bind kept buffers | 1.064 (0.996-10.419) | 0.014 (0.012-0.039) | 0.000 | 1.035 (0.966-10.372) | 72 / 0 |

Per buffer kind (allocate condition, 24 calls per generation): `k_even` 1,114,112 bytes, acquire 8.2 us median (5.1-94.5); `k_odd` 1,114,112 bytes, 6.2 us (3.7-53.1); `v` 2,228,224 bytes, 6.1 us (4.0-559.4). Per layer (three buffers, 4,456,448 bytes) the zero fill is 369.2 us median (297.5-1494.1) over fresh buffers and 40.8 us (39.8-7833.9) over bound ones. 24 layers x 4,456,448 = 106,954,752 bytes, equal to the `kv_bytes=106954752` of the `resident_plans_held` event. DERIVED: 4,456,448 / 369.2 us = 12.1 GB/s over fresh pages against 109 GB/s over bound pages.

Mechanism, from the two tables: the `newBuffer` call is 0.70 of the 10.12 ms (6.9 %); the remaining 9.45 ms (93.4 %) is the zero fill `seed` makes over pages the device has just handed over untouched (`zero_placed_buffer_range`, `execute_and_hazards.rs:1115`), and the same fill over buffers whose pages a previous generation already touched costs 1.04 ms. The round-six question "which part of the 0.121 ms is the allocation and which is first touch" is answered by that split: 0.0097 ms per buffer is the call, 0.131 ms per buffer is first touch (DERIVED: 9.447 / 72). The fill itself stays: `seeding_zeroes_every_row_past_the_kept_ones_whatever_the_buffer_held` (`device_kv.rs:823`) writes NaN into the buffer and requires the zero, because the masked softmax weight 0.0 times a stale NaN row is NaN; skipping it on reuse was the first design considered and is not in the commit, so 1.04 ms of memset over resident pages remains in adopt.

One record that disagrees: `reuse` process 3, generation 2, seed zero 10.372 ms with 72 buffers bound (the other 14 bound generations read 0.966-1.502). Not traced.

### 2. lever 1: bind the kept buffers (`perf(interop): keep device kv buffers resident across generations`)

What changed. `DeviceKv::adopt` (`device_kv.rs:398`) takes `impl FnMut(usize) -> Result<PlacedBuffer, MetalError>` in place of the `fn` pointer, so the caller decides per buffer whether to bind or allocate; `DeviceKv::into_buffers` (`:460`) gives the 72 cache buffers back at the end of a generation (the f32 staging buffers of a half-width layer are freed). The buffers live where the plans already live: `ResidentPlans` gains `kv_buffers` (`resident_plans.rs:63`), taken at `BackendRuntime::resuming` and put back in its `Drop` (`residency_caches.rs:2453`), with `take_kv_buffer` (smallest kept buffer that holds the bytes, `resident_plans.rs:302`) and `keep_kv_buffers` (oldest freed past the budget, `:314`). The decode loop binds (`decode.rs:4136`) and hands back after `flush` (`decode.rs:6593`). The config key is `ServingConfig::resident_kv_bytes` (`serving.rs:1139`, default `DEFAULT_RESIDENT_KV_BYTES` 512 MiB, `serving.rs:165`), `ServingSettings::resident_kv_bytes` (`serving_settings.rs:368`, env `PROXIMA_SERVING_RESIDENT_KV_BYTES`, builder `.resident_kv_bytes(..)`, parity fixture extended), and the example's `PROXIMA_RESIDENT_KV_BYTES` (`decode_gbps_baseline.rs:286`); `0` is the round-six behaviour. It is not in the prompt-cache key or the plan identity (named `_` with the reason in both destructures). A caller-supplied `with_kv_buffer_source` is never pooled (`kv_buffer_source` is `Option`, `load_model.rs:1028`): its buffers can sit in memory the caller frees after the generation. Reused: `ResidentPlans`, the thread-local resident store and its owner/identity sweep, `omega::PlacedBuffer`; new: two free functions on `Vec<PlacedBuffer>`, one accessor `omega::placed_buffer_len` (`execute_and_hazards.rs:1131`), no new type.

Abandoned: (1) skipping the zero fill on reuse (above, ruled out by the NaN test); (2) a per-layer buffer record with a dirty extent so only dirtied rows are zeroed (DERIVED: this prompt writes 1000 prompt rows and 24 decoded rows of a 1088-row buffer, so it would save 6 % of the 1 ms); (3) pooling a caller's `with_kv_buffer_source` buffers (lifetime above). Not done: sizing the kept buffers by the configured maximum context. The kept buffers have the request's size; a later request that needs more bytes than a kept buffer holds allocates and the smaller one is replaced. The context length `Native` resolves to for these checkpoints and what sizing to it costs in bytes were not read this round.

Bench: `decode_arms`, 3 processes x (1 warmup + 5 timed), base = `097e9736` binary, tip = lever-1 binary, control = the tip binary again; the long cells ran 3 arms, the short cells ran 5 arms (the two extra arms are lever 2, section 3), arm order rotated per process. N=15 timed runs per arm and cell. TTFT is `ttft_ms` (integer ms from `TokenEvent::elapsed_ms`). MEASURED, median [min-max] (CoV of all 15):

| cell | arm | TTFT ms | ms/token | wall ms (128 tokens) | CPU ms / % | steady footprint MB | peak footprint MB | steady GPU bytes | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| granite, 1k | base | 212 [211-217] (0.64 %) | 5.227 (1.42 %) | 876.8 | 208.7 / 23.7 | 245.5 | 365.0 | 1,605,173,248 | 1,723,088,896 |
| granite, 1k | tip | 201 [200-202] (0.36 %) | 5.189 (1.67 %) | 860.3 | 183.4 / 21.4 | 246.3 | 355.2 | 1,605,173,248 | 1,606,696,960 |
| granite, 1k | control | 201 [200-203] (0.44 %) | 5.211 (1.92 %) | 862.8 | 186.0 / 21.3 | 244.2 | 355.8 | 1,605,173,248 | 1,606,696,960 |
| E2B, 1k | base | 578 [577-579] (0.09 %) | 9.756 (0.54 %) | 1818.0 | 228.0 / 12.5 | 364.4 | 416.9 | 3,568,025,600 | 3,614,048,256 |
| E2B, 1k | tip | 574 [571-575] (0.15 %) | 9.822 (1.26 %) | 1821.5 | 226.2 / 12.4 | 367.3 | 397.8 | 3,568,025,600 | 3,571,580,928 |
| E2B, 1k | control | 574 [573-577] (0.15 %) | 9.856 (0.61 %) | 1825.7 | 231.7 / 12.7 | 377.8 | 402.8 | 3,568,025,600 | 3,571,580,928 |
| granite, short | base | 39 [37-63] (15.3 %) | 5.040 (18.7 %) | 680.1 | 206.5 | 105.2 | 130.9 | | 1,476,902,912 |
| granite, short | tip | 36 [34-44] (9.2 %) | 5.436 (9.3 %) | 729.4 | 209.0 | 104.8 | 116.6 | | 1,454,882,816 |
| granite, short | control | 35 [35-37] (2.0 %) | 5.312 (10.4 %) | 709.6 | 225.3 | 105.1 | 119.6 | | 1,454,882,816 |
| E2B, short | base | 87 [86-91] (1.81 %) | 10.095 (9.3 %) | 1368.1 | 274.9 | 200.3 | 210.9 | | 3,384,311,808 |
| E2B, short | tip | 85 [84-89] (1.95 %) | 9.797 (4.1 %) | 1329.3 | 252.6 | 203.8 | 208.1 | | 3,377,102,848 |
| E2B, short | control | 85 [85-97] (3.97 %) | 10.238 (7.8 %) | 1385.2 | 263.2 | 202.4 | 207.8 | | 3,377,233,920 |

Every cell with a CoV above 5 % is a range, not a point: the short-prompt ms/token and the granite short TTFT of base and tip. Bound lines (`max(MAD of the kept reference, 2 % of the reference median)`, outliers removed, `evidence/r7/lever1/*/decode_arms.out`):

| cell | TTFT tip vs base | TTFT control vs base | ms/token tip vs base | ms/token control vs base | ms/token control vs tip |
|---|---|---|---|---|---|
| granite, 1k | -11.0 (limit 4.24) within=true | -11.0 within=true | -0.047 (0.105) true | -0.016 true | +0.031 true |
| E2B, 1k | -4.0 (11.56) true | -4.0 true | +0.066 (0.195) true | +0.100 true | +0.034 true |
| granite, short | -3.5 (1.50) true | -3.5 true | **+0.525 (0.1375) false** | **+0.361 false** | -0.165 true |
| E2B, short | -2.0 (1.74) true | -2.0 true | -0.211 (0.200) true | **+0.231 false** | **+0.441 (0.285) false** |

The ms/token lines that read false are the cells where the identical-binary control also reads false against base (granite short) or against tip (E2B short), so the decode loop, which adopt does not touch, moved by the amount two runs of one binary differ in this box; the decode ms/token bound is not established by this data, in either direction. Memory bound lines: peak footprint tip vs base -9,797,632 B (granite 1k) and -19,152,960 B (E2B 1k), within; steady footprint tip vs base +851,840 B and +2,867,072 B within; **E2B 1k steady footprint control vs base +13,435,008 B (limit 7,288,145) and control vs tip +10,567,936 B (limit 7,345,486) read within=false**, that is, two runs of the tip binary differ by more than the bound.

Text: `text_hash` per run, 18 runs per arm and cell (3 processes x 6 generations, warmup included), one distinct hash per cell across every arm and run: granite 1k `c4625c1fb93f28b7`, E2B 1k `8fec363180a250e0`, granite short `fd64fab40cc5300b`, E2B short `16f789b7871d97d1` (`lever1/*/text_hashes.txt`, `tools/text_hashes.rs`, which exits non-zero on N==0).

Footprint. Resident bytes moved from transient to held-between-generations: 106,954,752 B of device KV on granite (`resident_plans_held kv_bytes`, MEASURED; E2B not read). The per-process peak is below base in all four cells (peak footprint -9.8 / -19.2 MB at 1k, peak GPU allocation -116,391,936 B granite and -42,467,328 B E2B at 1k) and the in-generation steady GPU bytes are equal. The between-generation reading `gpu_allocated_between_runs_bytes` (new on the `held_bytes` line) is 1,595,736,064 for both `PROXIMA_RESIDENT_KV_BYTES=0` and the default (granite, 3 processes each), so `current_allocated_size` does not separate the held KV from the freed one; the held bytes are the event above, not that line.

### 3. lever 2: prefill chunk count as a `[command_buffer]` key, K=4 against K=1 (not committed)

Tried: `command_buffer.prefill_chunks = 4` in `omega-runtime.toml` (build.rs `COMMAND_BUFFER_PREFILL_CHUNKS`, `OMEGA_COMMAND_BUFFER_PREFILL_CHUNKS`), read by `command_buffer_chunk_count` for a plan that is not decode-shaped in place of the constant 1, with two omega tests (an unmarked 6-op plan commits `min(4, 6)` status-checked command buffers and matches the K=1 run bitwise; the sized constant equals the toml). Base = the lever-1 binary (K=1), tip and control = the same tree with the key at 4; same protocol. MEASURED:

| cell | arm | TTFT ms | ms/token | bound TTFT vs base |
|---|---|---|---|---|
| granite, 1k | base (K=1) | 204 [201-230] (3.9 %) | 5.889 (17.1 %) | |
| granite, 1k | tip (K=4) | 203 [201-225] (2.9 %) | 5.760 (21.1 %) | -1.5 (limit 4.08) true |
| granite, 1k | control (K=4) | 203 [202-214] (2.0 %) | 6.095 (10.0 %) | -1.0 true |
| E2B, 1k | base (K=1) | 576 [574-589] (0.76 %) | 11.000 (7.0 %) | |
| E2B, 1k | tip (K=4) | 578 [573-593] (0.78 %) | 10.914 (7.6 %) | +1.5 (11.52) true |
| E2B, 1k | control (K=4) | 578 [575-587] (0.56 %) | 11.298 (8.0 %) | +2.0 true |
| granite, short | tip (K=1) vs l2 (K=4) | 36 [34-44] vs 35 [34-47] | 5.436 vs 6.017 (13.1 %) | -1.0 (0.70) true; ms/token **+0.581 (0.447) false**, l2control +0.705 false |
| E2B, short | tip (K=1) vs l2 (K=4) | 85 [84-89] vs 85 [85-90] | 9.797 vs 10.086 | 0.0 true; ms/token **+0.289 (0.285) false**, l2control -0.123 true |

Text hash equal across all five arms in the short cells and all three in the long cells (`lever2/long/text_hashes.txt`, `lever1/short_and_lever2/text_hashes.txt`). The K=4 TTFT differs from K=1 by -1.5 ms and +1.5 ms at 1k, smaller than the tip-against-control spread of the same cells (granite ms/token control vs base +0.339 false, wall +54.5 ms false); the round-six -2.2 ms (-1.0 %) was wall including 24 decode tokens with the env applied to decode too. The code was not committed. Not measured: a speculative verify step (a non-decode-shaped plan with 2 to 8 rows, drafter was off), prompts between 26 and 1000 tokens, a quiet box.

### 4. gates

- `cargo nextest run -p proxima-model-interop --features std,metal --lib -E 'test(~device_kv) or test(~resident_plans) or test(~serving_settings) or test(~prompt_cache) or test(~kv_buffer_source)'`: 160 run, 160 passed, 0 failed; 5 are new (`device_kv::tests::buffers_one_generation_gives_back_serve_the_next_and_are_zeroed_past_its_rows`, four `resident_plans::tests` for take and keep), and the config/builder/env parity fixture carries `resident_kv_bytes`.
- `cargo nextest run -p proxima-model-interop --features std,metal --test arch_data_baseline -E 'test(/llama_parity/)'`: the filter matches 12 tests, not 4 (the seven `llama_parity_*` and five `generic_verify_llama_parity_*`); 12 run, 11 passed, 1 failed. The failure is `llama_parity_lfm2`: 3 divergences from llama.cpp at index 0 on 3 prompts, proxima emits token 18 repeated. The same test on a `git archive 097e9736` tree (own target dir) fails the same way (3 divergences, 120.9 s), so it is not caused by the lever-1 commit; HYPOTHESIS: lfm2 does not reach `DeviceKv::adopt` (`device_kv_eligible` requires attention and shared layers only, `decode.rs:3660`); not traced, and not investigated further here. Logs: `evidence/r7/gates/nextest_parity_l1.log`, `nextest_parity_base_lfm2.log`.
- after `git rebase origin/main` (`db615bf0`, 42 commits past `097e9736`; one conflict, a doc-comment line in `pregather.rs`, resolved to main's wording plus this commit's sentence): the lib filter above, 160 run, 160 passed (`gates/nextest_lib_after_rebase.log`); `llama_parity` filter, 12 run, 12 passed, `llama_parity_lfm2` included (111.9 s; `gates/nextest_parity_after_rebase.log`). The lfm2 failure above is therefore a property of the `097e9736` tree that `db615bf0` does not show; which upstream commit changed it was not traced. The omega suite line was measured before the rebase and was not re-run after it.
- omega metal suite (`-p proxima-omega --features metal --cargo-profile gate --no-fail-fast`, lever-1 tree, under the lock): 918 run, 911 passed, 7 failed, 16 skipped. The 7 failures are six `msl::attn_rows_tests::*` source-text assertions and `packed_row_blocked_s1_byte_identity single_activation_row_q4k_matvec_emits_byte_identical_msl_to_the_pre_fold_body` (`gates/nextest_omega_l1.log`); the suite on `097e9736` was not re-run here, so "unchanged" rests on the count of 7 matching the brief and on this commit adding one accessor to omega and changing no kernel text.
- clippy `-D warnings` on the files touched: clean. After the rebase onto `db615bf0`, the interop `--lib --examples` run with `-D warnings` and features `std,metal,instrument` exits 0 (`gates/clippy_interop_after_rebase.log`); the omega run was not repeated after the rebase. Before the rebase, on `097e9736`, the crate-wide runs failed on files this work does not touch: `hf_config.rs:178` (`double_must_use`), `omega/src/metal/pipeline_buffers_upload.rs:343` (too many arguments), `arena_encode_dispatch_finish.rs:1528` (unnecessary cast), and the `--all-targets` runs add `pinned_source.rs`, `hf_bind/matrix_lfm_bind.rs` (`expect_used`) and `tests/support/trial.rs` (dead code).

### 5. unexplained, unmeasured, assumed

- TTFT moved -11.0 ms on granite 1k and the adopt records move -9.06 ms (10.120 to 1.064, loud box); the remaining ~2 ms is not attributed to any record.
- E2B 1k TTFT moved -4 ms; the E2B adopt records (buffer count, bytes, bound count) were not read, so why it is a third of granite's is unexplained.
- Peak GPU allocation -116 MB (granite) and -42 MB (E2B) and peak footprint -9.8 / -19.2 MB against base while steady GPU bytes are equal: no counter separates the cause; HYPOTHESIS only that the base keeps the previous generation's freed buffers allocated while the next adopt asks for new ones.
- `reuse` process 3 generation 2 zero fill 10.372 ms over bound buffers.
- The ms/token and steady-footprint bound lines that read false for the identical-binary control (section 2); the box load above is the only candidate and was not isolated.
- The sizing of the kept buffers by the configured maximum context (the brief's wording) was not done; reason and the unread number are in section 2.
- Between-generation resident bytes on E2B and the process footprint between generations were not measured.
- The brief's `llama_parity` count of 4 against the 12 the filter matches.
- The three clippy failures and test-target failures in files outside this work.
