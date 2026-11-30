//! Measure one local checkpoint through the public streaming API.
//!
//! Usage:
//! `cargo run -p proxima-model-interop --example bench_local --features std -- \
//!   /path/to/model.gguf cpu "prompt" 16 [batch_size] [ubatch_size]`
//!
//! Use `--features std,vulkan` and `vulkan` for the wgpu/Vulkan route, or
//! `--features std,cuda` and `cuda` for CUDA, or
//! `--features std,metal` and `metal` for Metal (macOS only). The
//! callback timestamps are wall-clock observations from the same client call:
//! TTFT is the prefill event boundary and TTNT is the mean interval between
//! generated-token events.  Speculation runs at the production default, so a
//! verify evaluation delivers several tokens back to back: single intervals are
//! bimodal and the mean is wall time per committed token, not per forward.
//! No derived number is presented as device time.
//!
//! Set `PROXIMA_VERIFY_GPU=1` to run the same prompt through CPU after the
//! measured GPU call and fail if greedy token IDs differ. This is an explicit
//! correctness gate, not part of the reported GPU timing.
//!
//! Pass `--activation-quantization` to run the GPU call with activation
//! quantization enabled in its numeric policy (the dp4a matvec path). The CPU
//! verification run keeps the default policy, so it compares against the
//! unquantized reference. The JSON record's `activation_quantization` field
//! states which arithmetic the measured run used.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::env;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::ops::ControlFlow;
use std::time::Instant;

use memmap2::{Mmap, MmapOptions};
use proxima_gguf::parse_complete;
use conflaguration::Settings;
use proxima_model_interop::{
    GPU_LAYERS_ALL, LoadedModel, Phase, PromptCacheConfig, ServingConfig, ServingSettings,
    classify_task,
};
use proxima_numeric::NumericFormat;

struct TtntJson(Option<f64>);

impl fmt::Display for TtntJson {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => write!(formatter, "{value:.3}"),
            None => formatter.write_str("null"),
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn math_mode_label(config: &ServingConfig<'_>) -> String {
    format!("{:?}", config.math_mode)
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn math_mode_label(_config: &ServingConfig<'_>) -> String {
    "n/a".to_owned()
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_local <model.gguf> <cpu|cuda|vulkan|metal> <prompt> [max_tokens] \
         [batch_size] [ubatch_size] [--gpu-memory-bytes N] [--activation-quantization]\n\
         cuda requires --features std,cuda; vulkan requires --features std,vulkan; metal requires --features std,metal (macOS only)"
    );
    std::process::exit(2)
}

fn rss_kib() -> Option<u64> {
    let mut status = String::new();
    File::open("/proc/self/status")
        .ok()?
        .read_to_string(&mut status)
        .ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse().ok())
}

/// Process CPU time sampled from `/proc`, in seconds. This is intentionally
/// process CPU rather than host CPU: it lets one compare serialized and
/// chunked runs as compute-bound or wait-bound without a second sampler.
#[cfg(target_os = "linux")]
fn process_cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let fields = stat
        .rsplit_once(')')?
        .1
        .split_whitespace()
        .collect::<Vec<_>>();
    let user_ticks: f64 = fields.get(11)?.parse::<u64>().ok()? as f64;
    let system_ticks: f64 = fields.get(12)?.parse::<u64>().ok()? as f64;
    // SAFETY: `_SC_CLK_TCK` is a constant query with no pointer arguments.
    let ticks_per_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    (ticks_per_second > 0).then_some((user_ticks + system_ticks) / ticks_per_second as f64)
}

#[cfg(not(target_os = "linux"))]
fn process_cpu_seconds() -> Option<f64> {
    None
}

#[cfg(feature = "cuda")]
fn cuda_memory_kib() -> Option<(u64, u64)> {
    let driver = omega::CudaDriver::new(0).ok()?;
    let (free, total) = driver.memory_info().ok()?;
    Some(((free / 1024) as u64, (total / 1024) as u64))
}

#[cfg(not(feature = "cuda"))]
fn cuda_memory_kib() -> Option<(u64, u64)> {
    None
}

fn memory_json(snapshot: Option<(u64, u64)>) -> String {
    snapshot.map_or_else(
        || "null".to_owned(),
        |(free_kib, total_kib)| format!("{{\"free_kib\":{free_kib},\"total_kib\":{total_kib}}}"),
    )
}

#[cfg(feature = "vulkan")]
fn require_vulkan_adapter() {
    if let Err(error) = omega::probe_wgpu() {
        eprintln!("bench_local: vulkan adapter unavailable: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "vulkan"))]
fn require_vulkan_adapter() {}

#[cfg(feature = "cuda")]
fn require_cuda_device() {
    let driver = match omega::CudaDriver::new(0) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("bench_local: cuda device unavailable: {error}");
            std::process::exit(1);
        }
    };
    if let Err(error) = driver.memory_info() {
        eprintln!("bench_local: cuda memory query unavailable: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "cuda"))]
fn require_cuda_device() {}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn require_metal_device() {
    // Metal is only available on macOS; just check that omega can initialize a command queue.
    // The actual device initialization happens when generating.
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn require_metal_device() {}

fn main() {
    let mut args = env::args().skip(1).peekable();
    let model_path = args.next().unwrap_or_else(|| usage());
    let backend = args.next().unwrap_or_else(|| usage());
    let prompt = args.next().unwrap_or_else(|| usage());
    let max_tokens = args
        .next_if(|value| !value.starts_with("--"))
        .map(|value| value.parse::<usize>().unwrap_or_else(|_| usage()))
        .unwrap_or(16);
    let batch_size = args
        .next_if(|value| !value.starts_with("--"))
        .map(|value| value.parse::<u32>().unwrap_or_else(|_| usage()));
    let ubatch_size = args
        .next_if(|value| !value.starts_with("--"))
        .map(|value| value.parse::<u32>().unwrap_or_else(|_| usage()));
    let mut gpu_memory_limit_bytes = None;
    let mut activation_quantization = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--gpu-memory-bytes" if gpu_memory_limit_bytes.is_none() => {
                gpu_memory_limit_bytes = Some(
                    args.next()
                        .unwrap_or_else(|| usage())
                        .parse::<u64>()
                        .unwrap_or_else(|_| usage()),
                );
            }
            "--activation-quantization" => activation_quantization = true,
            _ => usage(),
        }
    }
    if !matches!(backend.as_str(), "cpu" | "cuda" | "vulkan" | "metal") {
        usage();
    }
    if backend == "cuda" && !cfg!(feature = "cuda") {
        eprintln!("bench_local: cuda mode requires --features cuda");
        std::process::exit(2);
    }
    if backend == "vulkan" && !cfg!(feature = "vulkan") {
        eprintln!("bench_local: vulkan mode requires --features vulkan");
        std::process::exit(2);
    }
    if backend == "metal" && !cfg!(feature = "metal") {
        eprintln!("bench_local: metal mode requires --features metal");
        std::process::exit(2);
    }
    if backend == "metal" && !cfg!(target_os = "macos") {
        eprintln!("bench_local: metal is only supported on macOS");
        std::process::exit(2);
    }
    if backend != "cpu" && cfg!(all(feature = "cuda", feature = "vulkan")) {
        eprintln!(
            "bench_local: build exactly one of cuda or vulkan; both features select wgpu by default"
        );
        std::process::exit(2);
    }
    if backend == "vulkan" {
        require_vulkan_adapter();
    }
    if backend == "cuda" {
        require_cuda_device();
    }
    if backend == "metal" {
        require_metal_device();
    }

    let file = File::open(&model_path).expect("open GGUF checkpoint");
    // SAFETY: `file` remains alive for the lifetime of `file_bytes`, and the
    // mapping is read-only; LoadedModel borrows this view for the generation
    // call, avoiding a second allocation the size of the checkpoint.
    let file_bytes: Mmap = unsafe { MmapOptions::new().map(&file) }.expect("map GGUF checkpoint");
    let rss_before_load_kib = rss_kib();
    let parsed = parse_complete(&file_bytes).expect("parse GGUF checkpoint");
    let task_profile = classify_task(&parsed);
    eprintln!(
        "bench_local: task={} generation_supported={} architecture={:?} evidence={:?}",
        task_profile.task.name(),
        task_profile.generation_supported,
        task_profile.architecture,
        task_profile.evidence,
    );
    if !task_profile.generation_supported {
        eprintln!(
            "bench_local: refusing decoder-only generation for task {}; an encoder/task-specific graph is required",
            task_profile.task.name()
        );
        std::process::exit(3);
    }
    let settings = ServingSettings::from_env().expect("PROXIMA_SERVING_* / PROXIMA_SPECULATIVE_* settings");
    let weight_precision = settings
        .weight_precision_rules()
        .expect("PROXIMA_SERVING weight precision rules");
    let base_config = settings.as_serving_config(&weight_precision);
    // the bench's historical KV format is F32 whatever the build's default cache
    // format is; an explicitly set env value wins so a run can label its own KV.
    let kv_key_quant = if env::var_os("PROXIMA_SERVING_KV_CACHE_KEY_QUANT").is_some() {
        base_config.kv_cache_key_quant
    } else {
        NumericFormat::Float32
    };
    let kv_value_quant = if env::var_os("PROXIMA_SERVING_KV_CACHE_VALUE_QUANT").is_some() {
        base_config.kv_cache_value_quant
    } else {
        NumericFormat::Float32
    };
    let numeric_policy = if activation_quantization {
        base_config.numeric_policy.with_activation_quantization(true)
    } else {
        base_config.numeric_policy
    };
    let serving_config = ServingConfig {
        model_path: &model_path,
        kv_cache_key_quant: kv_key_quant,
        kv_cache_value_quant: kv_value_quant,
        batch_size: batch_size.unwrap_or(base_config.batch_size),
        ubatch_size: ubatch_size.unwrap_or(base_config.ubatch_size),
        gpu_layers: if backend != "cpu" { GPU_LAYERS_ALL } else { 0 },
        gpu_memory_limit_bytes: gpu_memory_limit_bytes.or(base_config.gpu_memory_limit_bytes),
        gpu_correctness_fallback: base_config.gpu_correctness_fallback
            || env::var_os("PROXIMA_GPU_CORRECTNESS_FALLBACK").is_some(),
        prompt_cache: PromptCacheConfig::off(),
        numeric_policy,
        ..base_config
    };
    if env::vars().all(|(name, _)| {
        !name.starts_with("PROXIMA_SERVING_")
            && !name.starts_with("PROXIMA_SPECULATIVE")
            && !name.starts_with("PROXIMA_PROMPT_CACHE")
    }) {
        debug_assert_eq!(
            ServingSettings::default().as_serving_config(&[]),
            ServingConfig::default(),
            "no env set: settings must lower to the default the bench built before"
        );
    }
    eprintln!(
        "bench_local: effective speculative_types={:?} math_mode={} gdn_prefill_backend={:?} numeric_policy={:?}",
        serving_config.speculative.speculative_types,
        math_mode_label(&serving_config),
        serving_config.gdn_prefill_backend,
        serving_config.numeric_policy,
    );
    let loaded_model = LoadedModel::load_with_serving(&parsed, &file_bytes, &serving_config)
        .expect("bind GGUF checkpoint");
    let rss_after_load_kib = rss_kib();
    let gpu_memory_before = if backend == "cuda" {
        cuda_memory_kib()
    } else {
        None
    };
    let execution_backend = if serving_config.gpu_correctness_fallback && backend == "vulkan" {
        "cpu-fallback"
    } else {
        backend.as_str()
    };

    let started = Instant::now();
    let cpu_before = process_cpu_seconds();
    let mut ttft_ms = None;
    let mut token_times_ms = Vec::with_capacity(max_tokens);
    let mut events = 0_usize;
    let result =
        loaded_model.generate_streaming(&prompt, max_tokens, serving_config, &mut |event| {
            events += 1;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            match event.phase {
                Phase::Prefill { prompt_tokens } => {
                    ttft_ms = Some((prompt_tokens, elapsed_ms));
                }
                Phase::Token => token_times_ms.push(elapsed_ms),
            }
            ControlFlow::Continue(())
        });
    let (ids, text, stopped_by_eos) = result.expect("local generation");
    let verification = if backend != "cpu" && env::var_os("PROXIMA_VERIFY_GPU").is_some() {
        let cpu_config = ServingConfig {
            gpu_layers: 0,
            numeric_policy: base_config.numeric_policy,
            ..serving_config
        };
        let (cpu_ids, _cpu_text, _cpu_stopped_by_eos) = loaded_model
            .generate_streaming(&prompt, max_tokens, cpu_config, &mut |_| {
                ControlFlow::Continue(())
            })
            .expect("CPU verification generation");
        let matches = ids == cpu_ids;
        eprintln!(
            "bench_local: gpu_cpu_verification match={matches} gpu_ids={ids:?} cpu_ids={cpu_ids:?}"
        );
        Some((matches, cpu_ids))
    } else {
        None
    };
    let gpu_memory_after = if backend == "cuda" {
        cuda_memory_kib()
    } else {
        None
    };

    // A one-token run has no inter-token interval. Do not report a fake
    // zero-cost decode as a measured TTNT value.
    let ttnt_ms = if token_times_ms.len() >= 2 {
        Some(
            token_times_ms
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .sum::<f64>()
                / (token_times_ms.len() - 1) as f64,
        )
    } else {
        None
    };
    let total_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let ttnt_ms = TtntJson(ttnt_ms);
    let cpu_percent = match (cpu_before, process_cpu_seconds()) {
        (Some(before), Some(after)) if total_ms > 0.0 => {
            Some((after - before) * 100_000.0 / total_ms)
        }
        _ => None,
    };
    let cpu_percent = cpu_percent.map_or_else(|| "null".to_owned(), |value| format!("{value:.2}"));
    println!(
        "{{\"model\":{model_path:?},\"model_bytes\":{},\"backend\":{backend:?},\
         \"execution_backend\":{execution_backend:?},\
         \"rss_before_load_kib\":{},\"rss_after_load_kib\":{},\"prompt_tokens\":{},\
         \"gpu_memory_before\":{},\"gpu_memory_after\":{},\
         \"batch_size\":{},\"ubatch_size\":{},\"activation_quantization\":{},\
         \"speculative_types\":{:?},\"math_mode\":{:?},\"gdn_prefill_backend\":{:?},\"numeric_policy\":{:?},\
         \"cpu_percent\":{},\
         \"generated_tokens\":{},\"ttft_ms\":{},\"ttnt_ms\":{ttnt_ms:.3},\
         \"total_ms\":{total_ms:.3},\"events\":{events},\"stopped_by_eos\":{},\
         \"ids\":{ids:?},\"text\":{text:?},\"verification\":{}}}",
        file_bytes.len(),
        rss_before_load_kib.unwrap_or(0),
        rss_after_load_kib.unwrap_or(0),
        ttft_ms.map_or(0, |(tokens, _)| tokens),
        memory_json(gpu_memory_before),
        memory_json(gpu_memory_after),
        serving_config.batch_size,
        serving_config.ubatch_size,
        serving_config.numeric_policy.activation_quantization,
        format!("{:?}", serving_config.speculative.speculative_types),
        math_mode_label(&serving_config),
        format!("{:?}", serving_config.gdn_prefill_backend),
        format!("{:?}", serving_config.numeric_policy),
        cpu_percent,
        ids.len(),
        ttft_ms.map_or(0.0, |(_, elapsed)| elapsed),
        stopped_by_eos,
        verification.as_ref().map_or_else(
            || "null".to_owned(),
            |(matches, cpu_ids)| format!("{{\"matches\":{matches},\"cpu_ids\":{cpu_ids:?}}}"),
        ),
    );
    if verification.is_some_and(|(matches, _)| !matches) {
        std::process::exit(4);
    }
}
