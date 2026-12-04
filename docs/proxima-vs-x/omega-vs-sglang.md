# omega vs SGLang

SGLang is a GPU serving engine: RadixAttention prefix cache, continuous
batching, constrained decoding with jump-forward. omega is not a server. Its
counterparts are pieces inside `proxima-model-interop`: a per-model prompt
cache with a block radix trie, n-gram and draft-model speculation, and a
grammar-decoding spec that is written but not built. No SGLang arm, install or
number exists in this repo. Every number on this page comes from a fresh run
at a recorded commit; none has landed yet.

## Answer table

SGLang cells are "upstream docs, not verified here": no SGLang checkout is
available to this repo's tooling, and no SGLang code or install is referenced
in the tree. Outside `docs/proxima-vs-x`, the only mentions are `TODO.md:317`
and `proxima-tensor/specs/pipeline-as-data/frontier.md:198` (grep, case
insensitive).

| question | omega / proxima-model-interop | SGLang |
|---|---|---|
| what it is | model loader plus decode loop inside one process, no request server in this crate, `proxima-model-interop/src/generate/prompt_cache.rs:1-10` | serving engine, upstream docs, not verified here |
| prefix cache | per-model `PromptCache`: bounded LRU of `PrefixState`s keyed by token ids, `generate/prompt_cache.rs:1-10` | RadixAttention radix tree over cached KV, upstream docs, not verified here |
| prefix index | radix trie over fixed token blocks in an arena, longest-prefix in one root walk, `generate/prefix_trie.rs:1-12`; `block_tokens` default 64, `serving.rs:543-548,581` | radix tree at token granularity, upstream docs, not verified here |
| cache key | `CacheKey::of` destructures `ServingConfig` with no `..`, so a new config field forces a decision, `generate/prompt_cache_key.rs:1-12` | not verified here |
| reuse after divergence | chunk shift: move matching later runs and re-rotate K by the position delta, `generate/chunk_shift.rs:1-12` | not verified here |
| anticipatory prefill | `prewarm` and end-of-answer prewarm worker, `generate/prewarm.rs:1-12` | not verified here |
| batching | `parallel_sequences` slots, default 1, `serving.rs:765-766,1278`. Interleaved prefill and decode across sequences is documented "not yet implemented", `serving.rs:649-654` | continuous batching, upstream docs, not verified here |
| chunked prefill | `-b`/`-ub` micro-batches, defaults 2048/512, `serving.rs:135,143,780-792` | not verified here |
| speculative decoding | llama.cpp's five n-gram drafters as a closed enum, `generate/drafter.rs:1-12`; second-model draft, `generate/draft_model.rs:1-12`; default is `ngram-simple` ON, `serving.rs:441-459,1364` | not verified here |
| constrained decoding | spec only: `specs/proxnum-840-grammar-constrained-decoding/README.md` and its cards. No grammar code: grep for `lower_gbnf`, `GrammarRefusal` and `grammar_mask` over `proxima-model-interop`, `proxima-tensor` and `omega` finds 0 files. (`proxima-model-interop/src/serving_grammar.rs` holds `ReadSpec` and `AssembleStep`, not a grammar.) | grammar-constrained decoding with jump-forward, upstream docs, not verified here |
| jump-forward | named as an incumbent to read before designing, `TODO.md:316-317`; "jump-forward over forced spans" is an open item, `TODO.md:321` | feature of SGLang, upstream docs, not verified here |
| KV layout | per-layer `LayerCache` of packed K-even, K-odd, V rows plus an optional sliding-window ring, `generate/residency_caches.rs:957-967`, `generate/kv_ring.rs:1-10` | not verified here |
| backends | `Engine::{Cpu, Gpu}`, `omega/src/backend.rs:152-155`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}`, the last two behind `cuda-driver`, `omega/src/backend.rs:236-248`; WGSL is what the `Wgpu` driver renders, `omega/src/wgsl.rs:183` | CUDA-centred, upstream docs, not verified here |

## Measured

None against SGLang: no bench in the tree has an SGLang arm (grep for
`sglang` over `*.rs`, `Cargo.toml` and `scripts/` finds 0 files). The omega-only
benches a future head-to-head would reuse are listed below. Every value cell
reads `rerun pending` until a run lands; a ratio is omega over incumbent.

The only incumbent arm these benches carry is llama.cpp's `llama-server`
(`speculative_bench.rs:1853-1858` accepts only `--incumbent llama-server`;
`prompt_cache_bench.rs:133` takes `--llama-server-bin`). That comparison is
`omega-vs-llama-cpp.md`'s, not this page's.

| workload | numeric | backend | omega | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| `prompt_cache_bench --mode ttft`: time to first token, cache on vs off | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_bench --mode prewarm`: time to first token with and without end-of-answer prewarm | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_bench --mode follow_up`: follow-up draft hit rate | rerun pending | rerun pending | rerun pending | no arm | n/a | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_bench --mode shift`: time to first token, chunk-shifted prompt vs full prefill | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_bench --mode split`: cold prefill time at swept checkpoint intervals | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `prompt_cache_lookup_cost`: block-index lookup against the linear scan it replaced | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `speculative_bench --drafter ngram-simple`: median speedup, speculation ON over OFF | rerun pending | rerun pending | rerun pending | no arm | n/a | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| `speculative_bench --verify-width-sweep`: ms per verify forward by draft width | rerun pending | rerun pending | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `speculative_bench --prefill-throughput`: prefill tokens per second | rerun pending | rerun pending | rerun pending | no arm | n/a | higher | rerun pending | rerun pending | rerun pending | rerun pending |

Where each row's code and feature gate live, all under
`proxima-model-interop/`:

| bench | arm | features, `Cargo.toml` line |
|---|---|---|
| `prompt_cache_bench` | mode dispatch `examples/prompt_cache_bench.rs:2050-2055`; `run_ttft` `:1211`, `run_prewarm` `:1532`, `run_follow_up` `:1674`, `run_shift` `:2031`, `run_split` `:1255` | `std`, `metal`: `proxima-model-interop/Cargo.toml:624-625` |
| `prompt_cache_lookup_cost` | `examples/prompt_cache_lookup_cost.rs:14,38`, over `probes::lookup_cost` re-exported at `src/probes.rs:71` | `std`, `test-support`: `proxima-model-interop/Cargo.toml:843-844` |
| `speculative_bench` | `run_pairs_mode` `examples/speculative_bench.rs:1849`, `run_prefill_throughput_mode` `:2374`, `run_verify_width_sweep_mode` `:2431`, mode selection `:280-285` | `std`, `metal`: `proxima-model-interop/Cargo.toml:617-618` |

Not listed: `prompt_cache_bench --mode oracle` and `speculative_bench
--llama-parity` print token-id parity against `llama-server`, not a timing.
`proxima-numeric/benches/bench_kv_cache_codec.rs` compares omega's old KV
codec path with its new one (`bench_kv_cache_codec.rs:1-17`), a workload no
incumbent here runs.

## Run it

All three harnesses take a real model (`prompt_cache_bench`,
`speculative_bench`) or none (`prompt_cache_lookup_cost`). Model runs go
through the guard. Flags are read from the examples' own argument parsers
(`prompt_cache_bench.rs:132-141`, `speculative_bench.rs:178-271`). From the repo
root:

```
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example prompt_cache_bench -- \
  --mode ttft --model <model.gguf> --pairs 10 --out <ttft.jsonl>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example speculative_bench -- \
  --drafter ngram-simple --corpus proxima-model-interop/examples/data/speculative_corpus.jsonl \
  --pairs 5 --gpu-layers all <model.gguf>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example speculative_bench -- \
  --verify-width-sweep 0,4,16,48 --gpu-layers all <model.gguf>
scripts/guard-run.sh 1800 -- cargo run --release -p proxima-model-interop \
  --features std,metal --example speculative_bench -- \
  --prefill-throughput 2000,8000 --prefill-text proxima-model-interop/examples/data/war_and_peace.txt \
  --gpu-layers all <model.gguf>
cargo run --release -p proxima-model-interop --features std,test-support \
  --example prompt_cache_lookup_cost
```

`--mode` takes `oracle`, `ttft`, `split`, `prewarm`, `follow_up`, `shift`
(`prompt_cache_bench.rs:148-157`); the other modes use the same command with
`--mode` changed. `speculative_bench` selects its mode from its flags:
`--llama-parity`, then `--prefill-throughput`, then `--verify-width-sweep`,
else paired runs (`speculative_bench.rs:280-285`). `speculative_bench` refuses
a loud box unless `--force`, and then labels every line `unmeasured`
(`speculative_bench.rs:2721-2723`). `prompt_cache_lookup_cost` is not a model
run, so it needs no guard; the example's own doc comment names `--features std`
only, but `proxima-model-interop/Cargo.toml:843-844` also requires `test-support`.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| any SGLang number | an SGLang install and a harness arm sending the same token ids, as `speculative_bench --incumbent llama-server` and `prompt_cache_bench --llama-server-bin` do for llama-server |
| radix tree versus block trie lookup cost | an SGLang radix-tree arm beside `prompt_cache_lookup_cost`; today it times only omega's block index against its own linear scan |
| continuous batching | `PhaseSchedule::prefill_before_decode = false` is unbuilt, `serving.rs:649-654`; a multi-sequence bench needs it |
| constrained decoding | the grammar spec's cards 840-845, `specs/proxnum-840-grammar-constrained-decoding/cards/`; then a llama.cpp GBNF parity run |
| jump-forward | not designed; open item at `TODO.md:321` |
| a pinned machine and commit per run | the benches print no commit; the run records it from the checkout it ran on |

## Where the designs differ

| aspect | omega | SGLang |
|---|---|---|
| unit of reuse | whole `PrefixState` (ids, layer caches, length), `generate/residency_caches.rs:2320-2324`; matched by block hash chain | tree nodes of KV, upstream docs, not verified here |
| sliding-window layers | ring rows; a rewind past the ring slack needs a stored checkpoint, `proxima-tensor/specs/prefix-cache-reuse/SPEC.md:30-34,48` | not verified here |
| exactness | the contract is token-identical output to a fresh prefill on every reuse path, chunk shift included, `prefix-cache-reuse/SPEC.md:51`; `prompt_cache_bench --mode oracle` and `--mode shift` are what check it | not verified here |
| mask on device | grammar mask planned as an op lowered through omega, one row index per state, fixed op count whatever the grammar, grammar spec `specs/proxnum-840-grammar-constrained-decoding/README.md:16`; an equal op count across grammars is card 841's acceptance, `specs/proxnum-840-grammar-constrained-decoding/cards/841.md:17` | not verified here |
| XGrammar-style split | rejected: its patch needs a scatter `Reduce` that every GPU emitter refuses, grammar `specs/proxnum-840-grammar-constrained-decoding/README.md:25` | not verified here |
