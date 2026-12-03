# omega vs stable-diffusion.cpp

Counterpart of stable-diffusion.cpp tag `master-1052-f5df5f8`
(`proxima-model-interop/specs/flux2-klein/SPEC.md:3`): omega runs FLUX.2 klein
4B (Qwen3 text encoder, DiT, VAE) as `proxima-tensor` programs on Metal;
sd.cpp runs the same three weight files as ggml graphs. This page carries no
measured number. Every value cell in Measured reads `rerun pending`; the rerun
named under the table fills each one with a fresh run at a known commit.

## Answer table

| question | omega | stable-diffusion.cpp |
|---|---|---|
| who is faster, whole run, stage by stage, and on peak memory | Measured, one table | Measured |
| output correctness | image PSNR against the sd.cpp image (`proxima-model-interop/examples/image_psnr.rs:1-4`); text and latent stages against dumps (`proxima-model-interop/examples/flux2_klein.rs:598,614`) | the oracle |
| what runs the model | `build_dit`, `build_vae_decode`, `write_png`: `proxima-model-interop/src/diffusion/{dit.rs:671,vae.rs:493,png.rs:56}`; driver `examples/flux2_klein.rs` | ggml graphs, upstream docs, not verified here |
| backends | the harness builds Metal only (`scripts/flux2_klein_ab.sh:30-35`); the example takes `--features std,metal` | upstream build options, not verified here |
| backend choice | `gpu_driver = "auto"`, `omega/src/config.rs:132`; `PROXIMA_SERVING_*` overrides, `examples/flux2_klein.rs:9` | build time, upstream docs, not verified here |
| noise | `Philox::new(seed).normal(..)`, `examples/flux2_klein.rs:525` | upstream docs, not verified here |
| sampler, schedule | Euler steps over a `FlowMatchSchedule`, `STEPS` = 4: `examples/flux2_klein.rs:47,526` | upstream docs, not verified here |
| text encoder | Qwen3 taps at layers 8, 17, 26 (`examples/flux2_klein.rs:40`), 7680 wide (`:42`) | `--llm` takes the same `qwen_3_4b.safetensors` (`scripts/flux2_klein_ab.sh:23`) |

## Measured

One model, FLUX.2 klein 4B (`black-forest-labs/FLUX.2-klein-4B`,
`proxima-model-interop/specs/flux2-klein/SPEC.md:11`), the weight files as
shipped. One prompt, "a red fox sitting in fresh snow, morning light,
photograph", seed 42, 1024x1024, 4 steps (`scripts/flux2_klein_ab.sh:25-26`).
Backend is Metal: the only one with an omega arm. Every value cell, and date,
machine, commit and runs, reads `rerun pending`. The rerun fills them all:
date, machine, omega commit hash plus sd.cpp build, and run count. Ratio is
omega over sd.cpp. A row is qualified by `{numeric, backend, model}`
(`AGENTS.md`, "Long runs"). The parity rows come first and gate the timing
rows. Cite format: `file:line` of the harness code that produces the cell.

### FLUX.2 klein 4B, bf16 weights as shipped, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: image PSNR, omega image against sd.cpp image (`proxima-model-interop/examples/image_psnr.rs:1-4`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: text stage against `--text-reference` dump (`proxima-model-interop/examples/flux2_klein.rs:598`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: DiT latents against `--latent-reference` dump (`proxima-model-interop/examples/flux2_klein.rs:614`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| DiT load (`proxima-model-interop/examples/flux2_klein.rs:529`; sd.cpp `-v` log, `scripts/flux2_klein_ab.sh:21`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| text encode (`proxima-model-interop/examples/flux2_klein.rs:653`; sd.cpp `-v` log) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| DiT, 4 steps (`proxima-model-interop/examples/flux2_klein.rs:568`; sd.cpp `-v` log) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| VAE decode (`proxima-model-interop/examples/flux2_klein.rs:843`; sd.cpp `-v` log) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| in-process total (`proxima-model-interop/examples/flux2_klein.rs:863`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot wall, median of interleaved rounds (`scripts/flux2_klein_ab.sh:74-84`) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| max RSS (`scripts/flux2_klein_ab.sh:76-80`; a different quantity from peak footprint) | bf16 as shipped | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

Prerequisites, all outside this repo:

- Incumbent: stable-diffusion.cpp at tag `master-1052-f5df5f8` (`specs/flux2-klein/SPEC.md:3`), an unpatched `sd-cli` build with Metal. Source: https://github.com/leejet/stable-diffusion.cpp. `scripts/flux2_klein_ab.sh` exits 1 if `sd-cli` is missing (`:14-17`) and reads its path from `SD` (`:9`).
- Weights: `black-forest-labs/FLUX.2-klein-4B` (`proxima-model-interop/specs/flux2-klein/SPEC.md:11`) plus the Qwen3 4B text encoder and the FLUX.2 VAE the script names, `flux-2-klein-4b.safetensors`, `comfy/qwen_3_4b.safetensors`, `comfy/flux2-vae.safetensors` (`scripts/flux2_klein_ab.sh:22-24`), under the directory in `M` (`:8`). The script's own default for `M` is a local path; set `M`. The repository id of the text-encoder and VAE files is not recorded; see Gaps.

Model and GPU runs go through `scripts/guard-run.sh SECONDS -- COMMAND`
(`scripts/guard-run.sh:4`). The timeouts below are sized for three rounds per
side plus a release build.

Both arms, alternating, three rounds (fills every timing row; the script reads
`K` output root, `M` model dir, `SD` sd-cli path, `RUNS` rounds per side,
`scripts/flux2_klein_ab.sh:7-10`):

```sh
K=OUT_DIR M=MODEL_DIR SD=PATH/sd-cli RUNS=3 scripts/guard-run.sh 3600 -- scripts/flux2_klein_ab.sh
```

The sd.cpp arm runs `sd-cli -v --diffusion-model .. --llm .. --vae .. --vae-format flux2 -s 42 -W 1024 -H 1024 --steps 4 --cfg-scale 1.0`
(`scripts/flux2_klein_ab.sh:19-28`). The omega arm runs `cargo run --release -q -p proxima-model-interop --features std,metal --example flux2_klein -- --seed 42 --out <png>`
(`:30-35`). Output lands in `$K/ab` as `sd-<n>.{log,time,png}` and
`omega-<n>.*`. It prints `runs=`, per-side walls, median, CoV, max RSS, then
`wall_ratio=` (`:70-84`). The script does not stamp date, machine or commit;
record them beside its output.

Omega alone, one image, with the stage timings of the in-process rows
(`proxima-model-interop/examples/flux2_klein.rs:863`):

```sh
scripts/guard-run.sh 900 -- cargo run --release -p proxima-model-interop --features std,metal --example flux2_klein -- --seed 42 --out OUT.png
```

Flags: `--dir`, `--stage`, `--out`, `--text-reference`, `--seed`, `--profile`,
`--vae-op-profile`, `--latent-reference` (`examples/flux2_klein.rs:595-616`).
`--profile` and `--vae-op-profile` need `--features std,metal,instrument` on
macOS and return an error otherwise (`:620-624`).

Parity: score the omega image against the sd.cpp image (`image_psnr.rs:1-4`):

```sh
scripts/guard-run.sh 300 -- cargo run --release -p proxima-model-interop --example image_psnr -- ref.png omega.png
```

Per-stage micro-bench: bench target `flux2_klein`, `harness = false`,
`required-features = ["std", "metal"]` (`proxima-model-interop/Cargo.toml:704-707`);
it reads `PROXIMA_FLUX2_KLEIN_DIR` (`benches/flux2_klein.rs:75`). It has no
sd.cpp counterpart, so it fills no row of the table above:

```sh
scripts/guard-run.sh 1800 -- cargo bench -p proxima-model-interop --features std,metal --bench flux2_klein -- --quick
```

## Gaps

Only arms, harness flags and installs that do not exist yet:

| missing | what closes it |
|---|---|
| date, machine and commit stamp | `scripts/flux2_klein_ab.sh` prints none; add the three fields to its summary |
| parity inside the A/B script | the script compares walls only; run `image_psnr` on `$K/ab/sd-1.png` and `$K/ab/omega-1.png` after it, or call it from the script |
| stage timers for sd.cpp | the sd.cpp side is the `-v` log; a parser that extracts load, text, DiT and VAE times into the same columns does not exist |
| sd.cpp footprint | the script reads max RSS from `sd-1.time` only (`:76-80`); a per-round footprint capture does not exist |
| repository ids of the text encoder and VAE files | `SPEC.md` records the DiT repository only |
| backends other than Metal | no omega-vs-sd.cpp arm on CUDA, HIP, WGSL or CPU; `scripts/flux2_klein_ab.sh:30-35` builds Metal only, and no sd.cpp build on another backend is scripted |
| quantized weights | no arm; both sides read the shipped weight files |

## Where the designs differ

| aspect | omega | stable-diffusion.cpp |
|---|---|---|
| graph form | one op algebra; norm, modulation, attention and rope are generic lowerings | a ggml graph per module, upstream docs, not verified here |
| model-specific code | none by requirement: no model-name branch, model differences are config values, `proxima-model-interop/specs/flux2-klein/SPEC.md:27` | a model definition per family, upstream docs, not verified here |
| plan reuse | the DiT plans at step 1 (`proxima-model-interop/examples/flux2_klein.rs:529`) | upstream docs, not verified here |
