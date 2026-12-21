#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capability {
    pub id: &'static str,
    pub name: &'static str,
    pub targets: &'static [&'static str],
    pub consumers: &'static [&'static str],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    NoDevice,
    Refused(crate::render::Refusal),
}

pub const CAPABILITIES: &[Capability] = &[
    Capability {
        id: "C1",
        name: "plan-run",
        targets: &["cpu", "metal", "cuda", "hip", "wgpu"],
        consumers: &[
            "generate/mod.rs:114,170",
            "tools/proxima-cli/src/tensor_run.rs:8",
        ],
    },
    Capability {
        id: "C2",
        name: "candidate-report",
        targets: &["metal", "cuda", "wgpu"],
        consumers: &["examples/ouro_loopcd_lab/engine.rs:67,85-108"],
    },
    Capability {
        id: "C3",
        name: "dispatch-control",
        targets: &["metal"],
        consumers: &["generate/decode.rs:492-496", "generate/mod.rs:125"],
    },
    Capability {
        id: "C4",
        name: "placed-buffers",
        targets: &["metal"],
        consumers: &["generate/decode.rs:3061", "generate/device_kv.rs:60,431"],
    },
    Capability {
        id: "C5",
        name: "carried-state",
        targets: &["cuda"],
        consumers: &["generate/cuda_resident_plans.rs:19,114-119"],
    },
    Capability {
        id: "C6",
        name: "refit",
        targets: &["cpu", "metal", "cuda"],
        consumers: &["generate/mod.rs:127", "residency_caches.rs:4552,6322,5917"],
    },
    Capability {
        id: "C7",
        name: "kv-padding",
        targets: &["metal", "cuda"],
        consumers: &["residency_caches.rs:4325,4616"],
    },
    Capability {
        id: "C8",
        name: "expert-sources",
        targets: &["metal", "cuda"],
        consumers: &["generate/decode.rs:2398", "expert_sidecar.rs:791"],
    },
    Capability {
        id: "C9",
        name: "checkpoint-residency",
        targets: &["metal", "cuda"],
        consumers: &[
            "examples/ouro_loopcd_lab/checkpoint.rs:361",
            "generate/load_model.rs:777",
        ],
    },
    Capability {
        id: "C10",
        name: "variant-selection",
        targets: &["metal"],
        consumers: &["examples/ouro_loopcd_lab.rs:61"],
    },
    Capability {
        id: "C11",
        name: "kernel-emit",
        targets: &["metal", "cuda", "hip", "wgpu"],
        consumers: &[
            "proxima-model-interop/examples/plan_rows_diff.rs:12",
            "generate/device_kv.rs:1983",
        ],
    },
    Capability {
        id: "C12",
        name: "emit-diagnostics",
        targets: &["metal"],
        consumers: &["diffusion/dit.rs:1028", "kv_cache_format.rs:336-337"],
    },
    Capability {
        id: "C13",
        name: "device-open-probe",
        targets: &["cuda", "hip", "wgpu"],
        consumers: &[
            "cuda_async.rs:194,482-483",
            "proxima-model-interop/examples/bench_local.rs:132",
            "cuda_activation_census.rs:20,114",
        ],
    },
    Capability {
        id: "C14",
        name: "device-owner",
        targets: &["metal", "cuda"],
        consumers: &[
            "generate/serving_context.rs:13,445",
            "cuda_async.rs:16-21,336,972,1048,1111",
        ],
    },
    Capability {
        id: "C15",
        name: "numeric-config",
        targets: &["cpu", "metal", "cuda", "wgpu"],
        consumers: &["bind.rs:4007", "op_profile_step.rs:49"],
    },
    Capability {
        id: "C16",
        name: "timing",
        targets: &["metal", "cuda"],
        consumers: &[
            "examples/ouro_loopcd_lab/performance.rs:759",
            "proxima-model-interop/examples/dispatch_floor.rs:169",
        ],
    },
    Capability {
        id: "C17",
        name: "counters",
        targets: &["metal", "cuda"],
        consumers: &[
            "examples/gguf_generate.rs:897",
            "generate/row_repack_tests.rs:74",
        ],
    },
    Capability {
        id: "C18",
        name: "kernel-cache",
        targets: &["metal", "cuda", "wgpu"],
        consumers: &[],
    },
    Capability {
        id: "C19",
        name: "errors",
        targets: &["cpu", "metal", "cuda", "wgpu"],
        consumers: &["cuda_async.rs:58"],
    },
    Capability {
        id: "C20",
        name: "training-step",
        targets: &["cpu", "metal", "cuda", "wgpu"],
        consumers: &["tests/training_step_parity.rs"],
    },
    Capability {
        id: "C21",
        name: "coreml-edge",
        targets: &["coreml"],
        consumers: &["tests/mil_writer.rs"],
    },
    Capability {
        id: "C22",
        name: "mlx-edge",
        targets: &["mlx"],
        consumers: &["generate/mod.rs:64-65"],
    },
    Capability {
        id: "C23",
        name: "plan-introspection",
        targets: &["metal"],
        consumers: &["residency_caches.rs:6232"],
    },
    Capability {
        id: "C24",
        name: "dispatch-replay",
        targets: &["metal"],
        consumers: &[
            "proxima-model-interop/examples/norm_variant_ab.rs:485-558",
            "tests/granite_attention_variant_prefill.rs:326",
        ],
    },
];

fn compiled_in(label: &str) -> bool {
    let metal_lane = cfg!(all(feature = "metal", target_os = "macos"));
    match label {
        "cpu" => cfg!(feature = "cpu"),
        "metal" => metal_lane,
        "cuda" | "hip" => cfg!(feature = "cuda-driver"),
        "wgpu" => cfg!(feature = "wgpu-backend"),
        "coreml" => metal_lane && cfg!(feature = "coreml-lane"),
        "mlx" => metal_lane && cfg!(feature = "mlx-gdn"),
        _ => false,
    }
}

pub fn cells() -> Vec<(&'static str, &'static str, bool)> {
    let mut out = Vec::new();
    for row in CAPABILITIES {
        for label in row.targets {
            if compiled_in(label) {
                out.push((row.id, *label, *label == "hip"));
            }
        }
    }
    out
}
