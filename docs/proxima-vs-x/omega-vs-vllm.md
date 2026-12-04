# omega vs vLLM

vLLM is a GPU serving engine: PagedAttention (KV in fixed blocks), continuous
batching, prefix caching keyed by block hash. omega has no server and no
batched decode today. Its KV is one growing (or ring) row store per layer per
sequence; `parallel_sequences` defaults to 1, and interleaving prefill with
decode across sequences is documented "not yet implemented"
(`proxima-model-interop/src/serving.rs:649-654,1278`). Prefix reuse exists and
borrows vLLM's block-hash idea. No vLLM arm, install or number exists in this
repo. Every number on this page comes from a fresh run at a recorded commit;
none has landed yet.

## Answer table

vLLM cells are "upstream docs, not verified here", except the one design page
the research notes opened (`https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/`,
`proxima-tensor/specs/pipeline-as-data/research.md:187`), which this page
quotes only as the notes record it. No vLLM checkout is available to this
repo's tooling.

| question | omega / proxima-model-interop | vLLM |
|---|---|---|
| KV layout | per layer: packed `k_even`, `k_odd`, `v` row stores and an optional ring, `generate/residency_caches.rs:957-967`; one cache state enum per layer kind (attention, dense attention, short conv, SSM, shared-from), `:2251-2261` | fixed-size blocks in a pool, upstream docs, not verified here |
| paging | none for KV. A sliding layer keeps only the live window in a ring, `generate/kv_ring.rs:1-10`. MoE expert bytes are held in a per-layer, per-expert table, `proxima-model-interop/src/expert_slab.rs:1-12`, a different object | PagedAttention block table, upstream docs, not verified here |
| device KV | `DeviceKv` keeps rows in caller-owned buffers across a decode call; the host `LayerCache` is the source of truth between calls, `generate/device_kv.rs:1-14,139` | not verified here |
| KV storage format | `-ctk`: `Float32` or `Float16` K; K and V may differ, `serving.rs:767-772` | configurable KV dtype, upstream docs, not verified here |
| prefix hashing | entries cut into blocks of `block_tokens` (default 64), each hashed with the block before it, `serving.rs:543-548,581`; radix trie over those blocks, `generate/prefix_trie.rs:1-12` | block hash chain, upstream docs, not verified here |
| hybrid-layer key | planned: a hash chain over layer groups, each link binding token ids and the producer configuration up to that group, "mirroring vLLM's `(block_hash, group_id)`", `proxima-tensor/specs/pipeline-as-data/research.md:247-248`. Not built | `(block_hash, group_id)` key, intersection of per-group hits, as the notes record it, `research.md:187` |
| content-only lookup | per-entry bloom over block content, position-free, `generate/block_bloom.rs:1-12`; it reports candidates, rows are not moved | not verified here |
| rows moved after divergence | chunk shift with K re-rotation by the position delta, `generate/chunk_shift.rs:1-12` | not verified here |
| cache key safety | `CacheKey::of` destructures `ServingConfig` with no `..`, `generate/prompt_cache_key.rs:1-12` | not verified here |
| eviction | bounded LRU, `generate/prompt_cache.rs:1-10`; a cold-tier demote/promote trait, `ColdTier`, `generate/prompt_cache.rs:457-490` | LRU over free blocks, upstream docs, not verified here |
| batching | `parallel_sequences` (`-np`), default 1, `serving.rs:765-766,1278`; `AdmissionSchedule.max_concurrent_requests` only rejects, `serving.rs:637-641,1411-1415`. Micro-batching of one prompt is `-b`/`-ub`, 2048/512, `serving.rs:135,143,780-792` | continuous batching, upstream docs, not verified here |
| tensor parallelism | none found: grep for `nccl`, `tensor parallel`, `pipeline parallel` and `multi-gpu` (space, dash or underscore) over `omega/src`, `proxima-tensor/src`, `proxima-model-interop/src`, `TODO.md` and `docs/omega` returns 0 files | supported, upstream docs, not verified here |
| backends | `Engine::{Cpu, Gpu}`, `omega/src/backend.rs:152-155`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}`, the last two behind `cuda-driver`, `omega/src/backend.rs:236-248` | CUDA first, others upstream, not verified here |
| speculative decoding | n-gram drafters and a draft model, `generate/drafter.rs:1-12`, `generate/draft_model.rs:1-12`; default `ngram-simple` ON, `serving.rs:441-459,1364` | supported, upstream docs, not verified here |

## Measured

None against vLLM: no bench in the tree has a vLLM arm (grep for `vllm` over
`*.rs`, `Cargo.toml` and `scripts/` finds 0 files).
The omega-only benches a future head-to-head would reuse are listed below. Every
value cell reads `rerun pending` until a run lands; a ratio is omega over
incumbent.

| workload | numeric | backend | omega | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| `prompt_cache_bench --mode ttft`: time to first token, prefix cache on vs off | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_bench --mode shift`: time to first token, chunk-shifted prompt vs full prefill | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_lookup_cost`: block-index lookup against the linear scan it replaced | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `speculative_bench --drafter ngram-simple`: median speedup, speculation ON over OFF | rerun pending | rerun pending | rerun pending | no arm | n/a | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| `speculative_bench --verify-width-sweep`: ms per verify forward by draft width | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

Where each row's code and feature gate live, all under
`proxima-model-interop/`:

| bench | arm | features, `Cargo.toml` line |
|---|---|---|
| `prompt_cache_bench` | mode dispatch `examples/prompt_cache_bench.rs:2050-2055`; `run_ttft` `:1211`, `run_shift` `:2031` | `std`, `metal`: `proxima-model-interop/Cargo.toml:621-622` |
| `prompt_cache_lookup_cost` | `examples/prompt_cache_lookup_cost.rs:14,38`, over `probes::lookup_cost` re-exported at `src/probes.rs:71` | `std`, `test-support`: `proxima-model-interop/Cargo.toml:840-841` |
| `speculative_bench` | `run_pairs_mode` `examples/speculative_bench.rs:1849`, `run_verify_width_sweep_mode` `:2431`, mode selection `:280-285` | `std`, `metal`: `proxima-model-interop/Cargo.toml:614-615` |

The only incumbent arm these benches carry is llama.cpp's `llama-server`
(`speculative_bench.rs:1853-1858`, `prompt_cache_bench.rs:133`); that comparison is
`omega-vs-llama-cpp.md`'s. `proxima-numeric/benches/bench_kv_cache_codec.rs`
compares omega's old KV codec path with its new one
(`bench_kv_cache_codec.rs:1-17`) and is not listed: no incumbent runs that
workload.

## Run it

Model runs need `std` and `metal` (`proxima-model-interop/Cargo.toml:614-615`,
`:624-625`) and go through the guard. From the repo root:

```
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example prompt_cache_bench -- \
  --mode ttft --model <model.gguf> --pairs 10 --out <ttft.jsonl>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example prompt_cache_bench -- \
  --mode shift --model <model.gguf> --pairs 10 --out <shift.jsonl>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example speculative_bench -- \
  --drafter ngram-simple --corpus proxima-model-interop/examples/data/speculative_corpus.jsonl \
  --pairs 5 --gpu-layers all <model.gguf>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example speculative_bench -- \
  --verify-width-sweep 0,4,16,48 --gpu-layers all <model.gguf>
cargo run --release -p proxima-model-interop --features std,test-support \
  --example prompt_cache_lookup_cost
```

`--mode` takes `oracle`, `ttft`, `split`, `prewarm`, `follow_up`, `shift`
(`examples/prompt_cache_bench.rs:148-157`); flags at `:132-141`.
`speculative_bench` refuses a loud box unless `--force` (`speculative_bench.rs:2720-2726`), and then labels every
line `unmeasured` (`:2727-2730`).
`prompt_cache_lookup_cost` is not a model run, so it needs no guard; the
example's own doc comment names `--features std` only, but
`proxima-model-interop/Cargo.toml:840-841` also requires `test-support`.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| any vLLM number | a vLLM install and a harness arm sending identical token ids, as `speculative_bench --incumbent llama-server` does for llama-server |
| multi-sequence throughput | build `PhaseSchedule::prefill_before_decode = false` (`serving.rs:649-654`), then a bench at `parallel_sequences` above 1 |
| paged KV | no omega counterpart to measure; a design would start from `DeviceKv` (`device_kv.rs:139`) |
| per-layer-group cache key | the hash-chain key is a research item only, `research.md:247-248` |
| tensor parallelism | nothing in tree to measure; needs a multi-device omega path first |

## Where the designs differ

| aspect | omega | vLLM |
|---|---|---|
| KV allocation | contiguous growing rows per layer per sequence, ring for sliding layers | block pool, upstream docs, not verified here |
| what a cache entry is | a whole `PrefixState` (ids, layer caches, length), `generate/residency_caches.rs:2320-2324`, found through a trie of block hashes | per-block entries, upstream docs, not verified here |
| model coverage | one decode loop serves recurrent, SSM, short-conv and cross-layer shared KV layers, `residency_caches.rs:2251-2261` | hybrid manager groups layers by KV type, `research.md:187` |
| exactness | the contract is token-identical output to a fresh prefill on every reuse path, chunk shift included, `proxima-tensor/specs/prefix-cache-reuse/SPEC.md:51` | not verified here |
| scheduler | a request owns the loop; admission can refuse, no cross-sequence scheduling, `serving.rs:637-654` | iteration-level scheduler, upstream docs, not verified here |
