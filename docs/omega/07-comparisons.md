# Omega 07: comparisons

**Prerequisites:** [page 03](./03-train.md) and [page 04](./04-infer-an-llm.md): this page explains how omega is compared with what those pages ran, plus the whisper (page 05) and FLUX (page 06) paths.

**You will:** learn what a comparison row must carry, which harness produces each comparison, and why some comparisons are not like for like. The numbers themselves live in [`docs/proxima-vs-x/`](../proxima-vs-x/README.md), one page per incumbent, each row with its date, machine and commit.

**New concepts (in order):** what a comparison row must carry · where the numbers live · llama.cpp, by model · burn's own example, and why it is not the same workload · PyTorch · whisper.cpp · stable-diffusion.cpp · reading a comparison.

## 1. What a row must carry

A row needs the command, the build profile, the hardware, the date, the commit, the number of runs, the mean and the spread. Without those you cannot tell whether a difference is the code or the afternoon, so where one is missing the row says `gap` and names what would complete it.

The build profile is named per row, because a debug wall clock is not comparable to a release one, and so is the load the row was taken under. A model row is also qualified by `{numeric, backend, model}`: one cell per triple, never a merged column.

## 2. Where the numbers live

This page carries no numbers. Every comparison is rerun at a recorded commit and written to its page in `docs/proxima-vs-x/`:

| target | page | harness |
|---|---|---|
| llama.cpp | [omega-vs-llama-cpp](../proxima-vs-x/omega-vs-llama-cpp.md) | `proxima-model-interop/examples/kv_scoreboard.rs` with `tools/llama-arm`; `scripts/bench-vs-ggml.sh` for single ops |
| burn | [omega-vs-burn](../proxima-vs-x/omega-vs-burn.md) | `scripts/burn_reference` |
| PyTorch | [omega-vs-pytorch](../proxima-vs-x/omega-vs-pytorch.md) | none in the tree, section 5 |
| whisper.cpp | [omega-vs-whisper-cpp](../proxima-vs-x/omega-vs-whisper-cpp.md) | the `whisper` example against a whisper.cpp build |
| stable-diffusion.cpp | [omega-vs-stable-diffusion-cpp](../proxima-vs-x/omega-vs-stable-diffusion-cpp.md) | `scripts/flux2_klein_ab.sh` |

Ratios on those pages are omega over incumbent, so below 1.0x omega takes less time or memory.

## 3. llama.cpp: the result depends on the model

omega and llama.cpp are measured through one harness on the same prompt ids: `kv_scoreboard` drives omega and, through `tools/llama-arm`, libllama at a pinned build. A prefill time derived from TTFT is not a measurement; each engine's timer is read directly. Before any timing row, a parity row checks that both engines produce the same token ids on the chosen config; a config that fails parity gets no timing row.

The result depends on the model and the backend. One prompt on one machine says nothing about another model, which is why the comparison page has one table per model.

Two things move these numbers more than the code does:

- The first request after a build pays a pipeline compile on Metal. Compare warm requests with warm requests, and report the cold first request as its own row.
- Load average. A run on a loaded machine can move decode time by a multiple, so every row carries the load at start, and runs are admitted only on a quiet box.

## 4. burn: training on MNIST

burn's MNIST example is not page 03's workload. Read its schedule before any number: `items_total: 320000`, `epoch_total: 20`, batch 256 (burn's `examples/mnist/src/training.rs`, line 43), an AdamW optimizer with cautious weight decay (the same file, lines 64-65), and a two-convolution model with dropout before its linear layers (burn's `model.rs`, lines 15-23 and 34-40). Page 03 trains a 784-128-10 MLP over 8,000 images for 4 epochs. **These are not the same workload**, so their wall clocks are not comparable, and there is no accuracy number to set beside page 03's.

```sh
cd <burn 0.19.1 checkout>/examples/mnist
cargo run --release --no-default-features --features ndarray --example mnist -j 2
```

The comparable row is inference, not training: `scripts/burn_reference` runs burn and proxima on the same ONNX MNIST model, and its numbers are on the burn page.

**Gap.** A comparable training row needs burn configured to page 03's network and schedule (784-128-10, 8,000 examples, batch 32, 4 epochs), which means editing burn's `examples/mnist/src/model.rs` and `examples/mnist/src/training.rs` (lines 39-45).

## 5. PyTorch

**Gap.** There is no PyTorch row that can be rerun today. A per-step train-step comparison was taken once against `proxima-onnx/scripts/torch_reference/train_bench.py` (`proxima-tensor/docs/discipline.md:14478`; the proxima arm is the `train-step-bench` lane, whose header names that script, `proxima-autograd/benches/train_step_lane.rs:6-7`). That script is no longer in the tree, so the row cannot be reproduced and is not quoted here. Two artifacts would complete it:

- the restored torch harness, for the per-step row;
- a PyTorch run of the same 784-128-10 MLP for four epochs on the same idx files, reporting the three numbers page 03 reports: first-epoch mean loss, last-epoch mean loss, and test accuracy.

Until then page 03's numbers are comparable to burn's ONNX inference only.

## 6. whisper.cpp

omega transcribes jfk.wav (11 s) end to end (page 05). The first row on the comparison page is parity: omega's token ids against whisper.cpp's on the same model. Timing rows follow only where ids match.

The like-for-like incumbent is whisper.cpp greedy (`-bs 1 -bo 1`), because omega's decode is greedy. whisper.cpp's defaults (beam 5, best-of-5) do more decode work, so a defaults row is reported separately and never stands in for the greedy one. A stage breakdown (mel, encode, decode, footprint) is what says where a gap lives; a wall clock alone does not.

## 7. stable-diffusion.cpp

FLUX.2 klein 4B, 1024x1024, 4 Euler steps, seed 42, against `sd-cli`. `scripts/flux2_klein_ab.sh` interleaves omega and sd.cpp rounds in one window, so both see the same machine state. Report the stages (text encode, DiT steps, VAE decode, model load, peak footprint) beside the wall clock, because they can disagree. A run straight after the other engine's run can inherit an evicted page cache, which is why the rounds alternate and the first round is reported apart.

## 8. Reading a comparison

- The llama.cpp, whisper.cpp and sd.cpp rows run the same weights on both sides, so the times are comparable. A result on one model says nothing about another.
- Training is comparable only if both sides use the same data files and the same network; page 03 fixes omega's side, and section 4 shows that burn's shipped example does not.
- A gap is missing evidence. A benchmark nobody ran says which artifact is missing; it does not say how fast the code is.
