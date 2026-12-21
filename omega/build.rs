// build-time sizing for omega's MSL kernel selection over
// `omega-runtime.toml` -- resolution mechanics (`SizingSource::resolve_int`,
// `require_nonzero`/`require_nonneg`) come from `proxima_build::sizing`, the
// one definition `proxima-tensor/build.rs` also calls; the cross-axis
// validators below are omega's own kernel-geometry rules. See
// `src/sized.rs`'s module doc for the two-family split this generated
// module feeds.
use std::env;
use std::fs;
use std::path::PathBuf;

use proxima_build::sizing::{SizingSource, require_nonneg, require_nonzero};
use proxima_numeric::NumericFormat;

fn main() {
    emit_sizing_consts();
    emit_lower_front();
    emit_mlx_presence();
}

/// `proxima_lower_front` marks a build that compiles a caller of the shared bind-and-lower front
/// (`bind_plan::lower_for`). A cfg alias keeps the gate one list: the CPU joins it by adding its
/// feature name below.
fn emit_lower_front() {
    println!("cargo:rustc-check-cfg=cfg(proxima_lower_front)");
    let enabled = |name: &str| env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let on_macos = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|target| target == "macos");
    let metal = enabled("METAL") && on_macos;
    if metal
        || ["CPU", "WGPU_BACKEND", "CUDA_DRIVER"]
            .into_iter()
            .any(enabled)
    {
        println!("cargo:rustc-cfg=proxima_lower_front");
    }
}

/// Detects an explicitly provisioned MLX C++ installation at build time.
/// This is only a capability marker; execution remains opt-in until the
/// native adapter proves parity against the tensor reference.
fn emit_mlx_presence() {
    println!("cargo:rustc-check-cfg=cfg(proxima_mlx)");
    println!("cargo:rerun-if-env-changed=PROXIMA_MLX_PREFIX");
    let Some(prefix) = env::var_os("PROXIMA_MLX_PREFIX") else {
        if env::var_os("CARGO_FEATURE_MLX_GDN").is_some() {
            panic!(
                "mlx-gdn requires PROXIMA_MLX_PREFIX with mlx/include/mlx/mlx.h and mlx/lib/libmlx.dylib"
            );
        }
        return;
    };
    let prefix = PathBuf::from(prefix);
    let header = prefix.join("include/mlx/mlx.h");
    let library = prefix.join("lib/libmlx.dylib");
    if header.is_file() && library.is_file() {
        if env::var_os("CARGO_FEATURE_MLX_GDN").is_some() {
            cc::Build::new()
                .cpp(true)
                .file("src/mlx_bridge.cc")
                .std("c++20")
                .flag(format!("-isystem{}", prefix.join("include").display()))
                .compile("proxima_mlx_bridge");
            println!("cargo:rustc-cfg=proxima_mlx");
            println!("cargo:rustc-env=PROXIMA_MLX_PREFIX={}", prefix.display());
            println!(
                "cargo:rustc-link-search=native={}",
                prefix.join("lib").display()
            );
            println!("cargo:rustc-link-lib=dylib=mlx");
            println!("cargo:rerun-if-changed=src/mlx_bridge.cc");
        }
    } else if env::var_os("CARGO_FEATURE_MLX_GDN").is_some() {
        panic!(
            "mlx-gdn requires MLX headers and library under {}",
            prefix.display()
        );
    }
}

/// Cross-axis validation for the tiled-GEMM geometry (principle 8: these
/// rules live with the profile type, i.e. right here alongside the values
/// they constrain, not scattered into the consuming kernel emitter).
/// `block_m`/`block_n` must be a whole number of `2 * TILE_DIM` (2
/// simdgroup halves, `TILE_DIM`(8)-wide `simdgroup_matrix` fragments each —
/// see `omega/src/msl.rs`'s `TILED_GEMM_NSG` doc) or the row/col-half
/// pointer arithmetic in `push_tiled_gemm_body` reads a fragment straddling
/// two logical halves. `block_k` must divide 256 (`Q4K_BLOCK_ELEMENTS`)
/// evenly: every real Q4_K reduction extent is a whole multiple of 256
/// (`classify_packed_row_block`'s own gate), so this is what guarantees the
/// tiled kernel's `k0` loop always lands exactly on `u.reduction_total`
/// without a per-iteration bounds check.
fn require_multiple_of_sixteen(name: &str, value: usize) -> usize {
    assert!(
        value.is_multiple_of(16),
        "{name} must be a multiple of 16; got {value}"
    );
    value
}

fn require_divides_q4k_block(name: &str, value: usize) -> usize {
    assert!(
        256usize.is_multiple_of(value),
        "{name} must evenly divide 256 (Q4K_BLOCK_ELEMENTS); got {value}"
    );
    value
}

/// ROW 113's weight-staging amortization (`push_tiled_gemm_body`'s
/// `q4k_header_for`/`q4k_run8` loop, replacing the per-element `q4k_element`
/// rederive) batches the nibble extract 8 elements at a time
/// (`q4k_run8`'s own fixed width). Combined with [`require_divides_q4k_block`]
/// (a power-of-two divisor of 256), this guarantees `block_k` is always
/// either <= the Q4_K sub-block width (32) or a whole multiple of it, so
/// `push_tiled_gemm_body`'s per-row staging loop never has a ragged
/// remainder chunk.
fn require_multiple_of_eight(name: &str, value: usize) -> usize {
    assert!(
        value.is_multiple_of(8),
        "{name} must be a multiple of 8; got {value}"
    );
    value
}

/// The `[grid]` keys are 32-bit hardware facts: a `uint` thread index or a
/// per-axis threadgroup count cannot hold more, so a larger value would
/// reintroduce the silent truncation this section exists to end.
fn require_within_u32(name: &str, value: usize) -> usize {
    assert!(
        u32::try_from(value).is_ok(),
        "{name} must fit a 32-bit thread index (<= {}); got {value}",
        u32::MAX
    );
    value
}

/// `[attention_decode].index_bits` picks the integer width of the decode
/// split kernels' index arithmetic: the two widths Metal has (`int`, `long`).
fn require_index_bits(name: &str, value: i64) -> i64 {
    assert!(
        value == 32 || value == 64,
        "{name} must be 32 or 64; got {value}"
    );
    value
}

/// [`crate::sized::PACKED_ROW_BLOCK_SIMDGROUPS`]'s cross-axis rule: a power
/// of two (so `simdgroups * SIMD_WIDTH` is always a clean multiple of
/// `SIMD_WIDTH`, the invariant `msl.rs`'s row-blocked kernel body's
/// `gid / SIMD_WIDTH` output-index math depends on) and no larger than 32
/// (`simdgroups * SIMD_WIDTH` <= 1024, the per-threadgroup thread ceiling
/// every Apple GPU family this crate targets enforces).
fn require_power_of_two_le_32(name: &str, value: usize) -> usize {
    assert!(
        value.is_power_of_two(),
        "{name} must be a power of two; got {value}"
    );
    assert!(value <= 32, "{name} must be <= 32; got {value}");
    value
}

/// `[attention_decode].keys_in_flight` is llama.cpp's `NE`: the keys one
/// simdgroup walks at once, so `32 / NE` lanes span a key's head dim. Only
/// the widths the kernel's fixed shuffle ladder covers (8, 16 or 32 lanes
/// per key) are legal.
fn require_decode_keys_in_flight(name: &str, value: usize) -> usize {
    assert!(
        matches!(value, 1 | 2 | 4),
        "{name} must be 1, 2 or 4 (32 / lanes-per-key); got {value}"
    );
    value
}

/// [`crate::sized::WIDE_COOPERATIVE_REDUCE_MAX_WIDTH`] must stay a whole
/// number of simdgroups: `msl::push_cooperative_reduce_tail`'s two-level
/// fold divides the chosen width by `SIMD_WIDTH` to size its `threadgroup`
/// partials array, and `msl::cooperative_reduce_width` only ever rounds UP
/// to a multiple of 32 before clamping against this cap — a cap that is not
/// itself a multiple of 32 would silently clamp a wide reduce down to a
/// width its own preceding `next_multiple_of(32)` never produces.
fn require_multiple_of_thirty_two(name: &str, value: usize) -> usize {
    assert!(
        value.is_multiple_of(32),
        "{name} must be a multiple of 32 (SIMD_WIDTH); got {value}"
    );
    value
}

/// `[kv_padding].default` is the one name `KvPaddingPolicy` parses; a typo here
/// would otherwise become a silent `Auto` at every runtime default.
fn require_kv_padding(name: &str, value: String) -> String {
    assert!(
        matches!(value.as_str(), "auto" | "padded" | "exact"),
        "{name} must be auto, padded or exact; got {value}"
    );
    value
}

/// `[attention_rows].mma_min_query_rows` below 2 would route K = 1 off the
/// decode split form.
fn require_at_least(name: &str, minimum: usize, value: i64) -> usize {
    let value = usize::try_from(value)
        .unwrap_or_else(|_| panic!("{name} must be a non-negative integer; got {value}"));
    assert!(
        value >= minimum,
        "{name} must be at least {minimum}; got {value}"
    );
    value
}

/// Thin panic-on-error wrapper over `proxima_build::sizing::SizingSource`'s
/// `resolve_int` (principle 12: every override consulted emits its own
/// `cargo:rerun-if-env-changed` line, so a cached build never ignores it) --
/// build.rs has no caller to propagate a `Result` to, so this is where the
/// shared library's typed error becomes the build-time panic every other
/// `require_*` rule below already assumes.
fn resolve_int(source: &SizingSource, section: &str, key: &str) -> i64 {
    source
        .resolve_int(section, key)
        .unwrap_or_else(|err| panic!("{err}"))
}

fn resolve_str(source: &SizingSource, section: &str, key: &str) -> String {
    source
        .resolve_str(section, key)
        .unwrap_or_else(|err| panic!("{err}"))
}

/// A numeric format name the runtime resolves through `NumericFormat::from_name`: a name that
/// resolves to nothing fails the build, so a misspelled device fact never reaches a grant as `None`.
fn resolve_format_name(source: &SizingSource, section: &str, key: &str) -> String {
    let name = resolve_str(source, section, key);
    assert!(
        NumericFormat::from_name(&name).is_some(),
        "{section}.{key} = {name:?} names no numeric format"
    );
    name
}

/// Reads `omega-runtime.toml`, emits `OUT_DIR/omega_sized.rs`. A new
/// execution-policy key follows the same `resolve_int` + `require_nonzero` +
/// generated-`pub const` shape `packed_row_block.simdgroups` and
/// `tiled_gemm.min_tokens` already do (`cooperative_reduce.min_len` is the
/// exception that needs `require_nonneg` instead: 0 is a legal, meaningful
/// value for it).
/// `TILED_GEMM_MIN_TOKENS` is `feature = "metal-tiled-gemm"`-only in
/// `src/sized.rs` (the tiled path has no meaning without it), so this only
/// emits the line when Cargo reports the feature active for THIS build — on
/// every other build the generated file simply omits it, keeping the private
/// `generated` module free of an unreferenced (dead-code-linted) constant,
/// the same convention `proxima-tensor/build.rs`'s
/// `CARGO_FEATURE_COHORT_STAGED_GRAPH` branch uses.
#[allow(clippy::expect_used)]
fn emit_sizing_consts() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set by cargo");
    let root = SizingSource::load(&manifest_dir, "omega-runtime.toml", "OMEGA")
        .unwrap_or_else(|err| panic!("{err}"));

    let mut out =
        String::from("// AUTO-GENERATED by build.rs from omega-runtime.toml. DO NOT EDIT.\n");

    let packed_row_block_simdgroups = require_power_of_two_le_32(
        "packed_row_block.simdgroups",
        require_nonzero(
            "packed_row_block.simdgroups",
            resolve_int(&root, "packed_row_block", "simdgroups"),
        ),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_BLOCK_SIMDGROUPS: u64 = {packed_row_block_simdgroups};\n"
    ));

    let packed_row_block_q6k_rows = require_nonzero(
        "packed_row_block.q6k_rows",
        resolve_int(&root, "packed_row_block", "q6k_rows"),
    );
    out.push_str(&format!(
        "pub const PACKED_ROWS_PER_GROUP_Q6K: usize = {packed_row_block_q6k_rows};\n"
    ));

    let packed_row_scalar_run = require_nonzero(
        "packed_row_block.scalar_run",
        resolve_int(&root, "packed_row_block", "scalar_run"),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_SCALAR_RUN: usize = {packed_row_scalar_run};\n"
    ));

    let packed_row_ksplit_max = require_power_of_two_le_32(
        "packed_row_block.ksplit_max",
        require_nonzero(
            "packed_row_block.ksplit_max",
            resolve_int(&root, "packed_row_block", "ksplit_max"),
        ),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_KSPLIT_MAX: u64 = {packed_row_ksplit_max};\n"
    ));

    let packed_row_ksplit_rows = require_nonzero(
        "packed_row_block.ksplit_rows",
        resolve_int(&root, "packed_row_block", "ksplit_rows"),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_KSPLIT_ROWS: usize = {packed_row_ksplit_rows};\n"
    ));

    let packed_row_level_stage_budget_bytes = require_nonzero(
        "packed_row_block.level_stage_budget_bytes",
        resolve_int(&root, "packed_row_block", "level_stage_budget_bytes"),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_LEVEL_STAGE_BUDGET_BYTES: usize = {packed_row_level_stage_budget_bytes};\n"
    ));

    let packed_row_lane_run_bytes = require_nonneg(
        "packed_row_block.lane_run_bytes",
        resolve_int(&root, "packed_row_block", "lane_run_bytes"),
    );
    if packed_row_lane_run_bytes != 0 {
        require_power_of_two_le_32("packed_row_block.lane_run_bytes", packed_row_lane_run_bytes);
    }
    out.push_str(&format!(
        "pub const PACKED_ROW_LANE_RUN_BYTES: usize = {packed_row_lane_run_bytes};\n"
    ));

    let cooperative_reduce_min_len = require_nonneg(
        "cooperative_reduce.min_len",
        resolve_int(&root, "cooperative_reduce", "min_len"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_REDUCE_MIN_LEN: u64 = {cooperative_reduce_min_len};\n"
    ));

    let cooperative_serial_below_len = require_nonneg(
        "cooperative_reduce.serial_below_len",
        resolve_int(&root, "cooperative_reduce", "serial_below_len"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_SERIAL_BELOW_LEN: u64 = {cooperative_serial_below_len};\n"
    ));

    let cooperative_serial_min_outputs = require_nonneg(
        "cooperative_reduce.serial_min_outputs",
        resolve_int(&root, "cooperative_reduce", "serial_min_outputs"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_SERIAL_MIN_OUTPUTS: u64 = {cooperative_serial_min_outputs};\n"
    ));

    let cooperative_reduce_unroll = require_nonzero(
        "cooperative_reduce.unroll",
        resolve_int(&root, "cooperative_reduce", "unroll"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_REDUCE_UNROLL: u64 = {cooperative_reduce_unroll};\n"
    ));

    let cooperative_reduce_prefetch_registers = require_nonzero(
        "cooperative_reduce.prefetch_registers",
        resolve_int(&root, "cooperative_reduce", "prefetch_registers"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_REDUCE_PREFETCH_REGISTERS: u64 = {cooperative_reduce_prefetch_registers};\n"
    ));

    let reciprocal_min_elements = require_nonneg(
        "elementwise.reciprocal_min_elements",
        resolve_int(&root, "elementwise", "reciprocal_min_elements"),
    );
    out.push_str(&format!(
        "pub const ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS: u64 = {reciprocal_min_elements};\n"
    ));

    let broadcast_simd_fold = require_nonneg(
        "cooperative_reduce.broadcast_simd_fold",
        resolve_int(&root, "cooperative_reduce", "broadcast_simd_fold"),
    );
    out.push_str(&format!(
        "pub const COOPERATIVE_REDUCE_BROADCAST_SIMD_FOLD: u64 = {broadcast_simd_fold};\n"
    ));

    let first_chunk_ops = require_nonneg(
        "command_buffer.first_chunk_ops",
        resolve_int(&root, "command_buffer", "first_chunk_ops"),
    );
    out.push_str(&format!(
        "pub const COMMAND_BUFFER_FIRST_CHUNK_OPS: u64 = {first_chunk_ops};\n"
    ));

    let growth_permille = require_nonneg(
        "command_buffer.growth_permille",
        resolve_int(&root, "command_buffer", "growth_permille"),
    );
    out.push_str(&format!(
        "pub const COMMAND_BUFFER_GROWTH_PERMILLE: u64 = {growth_permille};\n"
    ));

    let kv_padding_default = require_kv_padding(
        "kv_padding.default",
        resolve_str(&root, "kv_padding", "default"),
    );
    out.push_str(&format!(
        "pub const KV_PADDING_DEFAULT: &str = {kv_padding_default:?};\n"
    ));

    let wavefront_schedule = require_nonneg(
        "command_buffer.wavefront_schedule",
        resolve_int(&root, "command_buffer", "wavefront_schedule"),
    );
    out.push_str(&format!(
        "pub const COMMAND_BUFFER_WAVEFRONT_SCHEDULE: bool = {};\n",
        wavefront_schedule != 0
    ));

    let uniform_cache_entries = require_nonzero(
        "spans.uniform_cache_entries",
        resolve_int(&root, "spans", "uniform_cache_entries"),
    );
    out.push_str(&format!(
        "pub const UNIFORM_CACHE_ENTRIES: u64 = {uniform_cache_entries};\n"
    ));

    let lowered_cache_entries = require_nonzero(
        "lowered_cache.entries",
        resolve_int(&root, "lowered_cache", "entries"),
    );
    out.push_str(&format!(
        "pub const LOWERED_CACHE_ENTRIES: usize = {lowered_cache_entries};\n"
    ));

    for (key, name) in [
        ("queue_depth", "OWNER_QUEUE_DEPTH"),
        ("plan_capacity", "OWNER_PLAN_CAPACITY"),
        ("owned_host_bytes", "OWNER_OWNED_HOST_BYTES"),
    ] {
        let value = require_nonzero(&format!("owner.{key}"), resolve_int(&root, "owner", key));
        out.push_str(&format!("pub const {name}: usize = {value};\n"));
    }

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let cuda_tiled_min_tokens = require_nonzero(
            "contraction.cuda_tiled_min_tokens",
            resolve_int(&root, "contraction", "cuda_tiled_min_tokens"),
        );
        out.push_str(&format!(
            "pub const CUDA_TILED_CONTRACTION_MIN_TOKENS: u64 = {cuda_tiled_min_tokens};\n"
        ));
        let cuda_grouped_min_tokens = require_nonzero(
            "contraction.grouped_min_tokens",
            resolve_int(&root, "contraction", "grouped_min_tokens"),
        );
        out.push_str(&format!(
            "pub const CUDA_GROUPED_CONTRACTION_MIN_TOKENS: u64 = {cuda_grouped_min_tokens};\n"
        ));
        let cuda_mma_operand = resolve_format_name(&root, "contraction", "cuda_mma_operand");
        out.push_str(&format!(
            "pub const CUDA_MMA_OPERAND: &str = {cuda_mma_operand:?};\n"
        ));
        let cuda_word = resolve_str(&root, "contraction", "cuda_word");
        out.push_str(&format!("pub const CUDA_WORD: &str = {cuda_word:?};\n"));
    }

    if env::var_os("CARGO_FEATURE_METAL_TILED_GEMM").is_some() {
        let metal_mma_operand = resolve_format_name(&root, "contraction", "metal_mma_operand");
        out.push_str(&format!(
            "pub const METAL_MMA_OPERAND: &str = {metal_mma_operand:?};\n"
        ));
        let min_tokens = require_nonzero(
            "tiled_gemm.min_tokens",
            resolve_int(&root, "tiled_gemm", "min_tokens"),
        );
        out.push_str(&format!(
            "pub const TILED_GEMM_MIN_TOKENS: u64 = {min_tokens};\n"
        ));

        let early_min_tokens = require_nonzero(
            "tiled_gemm.early_min_tokens",
            resolve_int(&root, "tiled_gemm", "early_min_tokens"),
        );
        out.push_str(&format!(
            "pub const TILED_GEMM_EARLY_MIN_TOKENS: u64 = {early_min_tokens};\n"
        ));
        let early_formats = resolve_str(&root, "tiled_gemm", "early_formats");
        out.push_str(&format!(
            "pub const TILED_GEMM_EARLY_FORMATS: &str = {early_formats:?};\n"
        ));

        let grouped_min_tokens = require_nonzero(
            "grouped_gemm.min_tokens",
            resolve_int(&root, "grouped_gemm", "min_tokens"),
        );
        out.push_str(&format!(
            "pub const GROUPED_GEMM_MIN_TOKENS: u64 = {grouped_min_tokens};\n"
        ));

        let dense_min_threadgroups = require_nonzero(
            "tiled_gemm.dense_min_threadgroups",
            resolve_int(&root, "tiled_gemm", "dense_min_threadgroups"),
        );
        out.push_str(&format!(
            "pub const DENSE_TILED_MIN_THREADGROUPS: u64 = {dense_min_threadgroups};\n"
        ));
    }

    // The three tile edges are emitted in EVERY build, unlike the admission
    // policy beside them: `TiledGemmTile::CONFIGURED` is the geometry the
    // tiled-GEMM path falls back to and the dense GEMM's grid is cut by, and
    // the shape rule in `msl/tiled_gemm_tile.rs` reads it to pick a per-op
    // tile. Without the feature nothing dispatches a tiled GEMM, so the values
    // are unused rather than absent.
    {
        let block_m = require_multiple_of_sixteen(
            "tiled_gemm.block_m",
            require_nonzero(
                "tiled_gemm.block_m",
                resolve_int(&root, "tiled_gemm", "block_m"),
            ),
        );
        let block_n = require_multiple_of_sixteen(
            "tiled_gemm.block_n",
            require_nonzero(
                "tiled_gemm.block_n",
                resolve_int(&root, "tiled_gemm", "block_n"),
            ),
        );
        let block_k = require_multiple_of_eight(
            "tiled_gemm.block_k",
            require_divides_q4k_block(
                "tiled_gemm.block_k",
                require_nonzero(
                    "tiled_gemm.block_k",
                    resolve_int(&root, "tiled_gemm", "block_k"),
                ),
            ),
        );
        out.push_str(&format!("pub const TILED_GEMM_BLOCK_M: u64 = {block_m};\n"));
        out.push_str(&format!("pub const TILED_GEMM_BLOCK_N: u64 = {block_n};\n"));
        out.push_str(&format!("pub const TILED_GEMM_BLOCK_K: u64 = {block_k};\n"));
    }

    if env::var_os("CARGO_FEATURE_METAL_GROUPED_GEMM").is_some() {
        let route_segments = require_nonzero(
            "grouped_gemm.route_segments",
            resolve_int(&root, "grouped_gemm", "route_segments"),
        );
        let scan_ahead = require_nonzero(
            "grouped_gemm.scan_ahead",
            resolve_int(&root, "grouped_gemm", "scan_ahead"),
        );
        let prepass_entries = require_multiple_of_thirty_two(
            "grouped_gemm.prepass_entries",
            require_nonzero(
                "grouped_gemm.prepass_entries",
                resolve_int(&root, "grouped_gemm", "prepass_entries"),
            ),
        );
        let compacted_max_row_tiles = require_nonzero(
            "grouped_gemm.compacted_max_row_tiles",
            resolve_int(&root, "grouped_gemm", "compacted_max_row_tiles"),
        );
        out.push_str(&format!(
            "pub const GROUPED_GEMM_COMPACTED_MAX_ROW_TILES: u64 = {compacted_max_row_tiles};\n"
        ));
        let route_mode = resolve_str(&root, "grouped_gemm", "route_mode");
        let route_compacted = match route_mode.as_str() {
            "segments" => false,
            "compacted" => true,
            other => panic!(
                "grouped_gemm.route_mode must be \"segments\" or \"compacted\", got {other:?}"
            ),
        };
        out.push_str(&format!(
            "pub const GROUPED_GEMM_ROUTE_COMPACTED: bool = {route_compacted};\n"
        ));
        out.push_str(&format!(
            "pub const GROUPED_GEMM_ROUTE_SEGMENTS: u64 = {route_segments};\n"
        ));
        out.push_str(&format!(
            "pub const GROUPED_GEMM_SCAN_AHEAD: u64 = {scan_ahead};\n"
        ));
        out.push_str(&format!(
            "pub const GROUPED_GEMM_PREPASS_ENTRIES: u64 = {prepass_entries};\n"
        ));
    }

    let max_width = require_multiple_of_thirty_two(
        "wide_cooperative_reduce.max_width",
        require_nonzero(
            "wide_cooperative_reduce.max_width",
            resolve_int(&root, "wide_cooperative_reduce", "max_width"),
        ),
    );
    out.push_str(&format!(
        "pub const WIDE_COOPERATIVE_REDUCE_MAX_WIDTH: u64 = {max_width};\n"
    ));
    let broadcast_max_width = require_multiple_of_thirty_two(
        "wide_cooperative_reduce.broadcast_max_width",
        require_nonzero(
            "wide_cooperative_reduce.broadcast_max_width",
            resolve_int(&root, "wide_cooperative_reduce", "broadcast_max_width"),
        ),
    );
    out.push_str(&format!(
        "pub const BROADCAST_REDUCE_MAX_WIDTH: u64 = {broadcast_max_width};\n"
    ));

    let linear_thread_limit = require_within_u32(
        "grid.linear_thread_limit",
        require_nonzero(
            "grid.linear_thread_limit",
            resolve_int(&root, "grid", "linear_thread_limit"),
        ),
    );
    out.push_str(&format!(
        "pub const GRID_LINEAR_THREAD_LIMIT: u64 = {linear_thread_limit};\n"
    ));
    let max_threadgroups_x = require_within_u32(
        "grid.max_threadgroups_x",
        require_nonzero(
            "grid.max_threadgroups_x",
            resolve_int(&root, "grid", "max_threadgroups_x"),
        ),
    );
    out.push_str(&format!(
        "pub const GRID_MAX_THREADGROUPS_X: u64 = {max_threadgroups_x};\n"
    ));

    let group = require_power_of_two_le_32(
        "packed_row_multi_activation.group",
        require_nonzero(
            "packed_row_multi_activation.group",
            resolve_int(&root, "packed_row_multi_activation", "group"),
        ),
    );
    out.push_str(&format!(
        "pub const PACKED_ROW_ACTIVATION_GROUP: u64 = {group};\n"
    ));

    if env::var_os("CARGO_FEATURE_METAL_BUFFER_POOL").is_some() {
        let max_per_bucket = require_nonzero(
            "output_pool.max_per_bucket",
            resolve_int(&root, "output_pool", "max_per_bucket"),
        );
        out.push_str(&format!(
            "pub const OUTPUT_POOL_MAX_PER_BUCKET: usize = {max_per_bucket};\n"
        ));
    }

    if env::var_os("CARGO_FEATURE_METAL_PLAN_STABLE_BUFFERS").is_some() {
        let transient_cap = require_nonzero(
            "arena.transient_cap",
            resolve_int(&root, "arena", "transient_cap"),
        );
        out.push_str(&format!(
            "pub const ARENA_TRANSIENT_CAP: usize = {transient_cap};\n"
        ));
    }

    let attention_context_chunks_keys_per_chunk = require_nonzero(
        "attention_context_chunks.keys_per_chunk",
        resolve_int(&root, "attention_context_chunks", "keys_per_chunk"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_CONTEXT_KEYS_PER_CHUNK: u64 = {attention_context_chunks_keys_per_chunk};\n"
    ));
    let attention_context_chunks_cap = require_nonzero(
        "attention_context_chunks.cap",
        resolve_int(&root, "attention_context_chunks", "cap"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_CONTEXT_CHUNK_CAP: u64 = {attention_context_chunks_cap};\n"
    ));

    let cached_attention_threadgroup_memory_bytes = require_nonzero(
        "cached_attention.threadgroup_memory_bytes",
        resolve_int(&root, "cached_attention", "threadgroup_memory_bytes"),
    );
    out.push_str(&format!(
        "pub const CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES: u64 = {cached_attention_threadgroup_memory_bytes};\n"
    ));

    let attention_block_width = require_multiple_of_thirty_two(
        "attention_block.width",
        require_nonzero(
            "attention_block.width",
            resolve_int(&root, "attention_block", "width"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_BLOCK_WIDTH: u64 = {attention_block_width};\n"
    ));

    let gated_delta_net_head_k_dim_max = require_nonzero(
        "gated_delta_net.head_k_dim_max",
        resolve_int(&root, "gated_delta_net", "head_k_dim_max"),
    );
    out.push_str(&format!(
        "pub const GATED_DELTA_NET_HEAD_K_DIM_MAX: u64 = {gated_delta_net_head_k_dim_max};\n"
    ));

    let attention_splits_keys_per_split = require_nonzero(
        "attention_splits.keys_per_split",
        resolve_int(&root, "attention_splits", "keys_per_split"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_SPLIT_KEYS_PER_SPLIT: u64 = {attention_splits_keys_per_split};\n"
    ));
    let attention_splits_keys_per_split_at_scale = require_nonzero(
        "attention_splits.keys_per_split_at_scale",
        resolve_int(&root, "attention_splits", "keys_per_split_at_scale"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_SPLIT_KEYS_PER_SPLIT_AT_SCALE: u64 = {attention_splits_keys_per_split_at_scale};\n"
    ));
    let attention_splits_keys_per_split_decode = require_multiple_of_thirty_two(
        "attention_splits.keys_per_split_decode",
        require_nonzero(
            "attention_splits.keys_per_split_decode",
            resolve_int(&root, "attention_splits", "keys_per_split_decode"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_SPLIT_KEYS_PER_SPLIT_DECODE: u64 = {attention_splits_keys_per_split_decode};\n"
    ));
    let attention_splits_max = require_power_of_two_le_32(
        "attention_splits.max",
        require_nonzero(
            "attention_splits.max",
            resolve_int(&root, "attention_splits", "max"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_SPLIT_MAX: u64 = {attention_splits_max};\n"
    ));

    let attention_decode_keys_in_flight = require_decode_keys_in_flight(
        "attention_decode.keys_in_flight",
        require_nonzero(
            "attention_decode.keys_in_flight",
            resolve_int(&root, "attention_decode", "keys_in_flight"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_DECODE_KEYS_IN_FLIGHT: u64 = {attention_decode_keys_in_flight};\n"
    ));
    let attention_decode_keys_per_batch = require_nonzero(
        "attention_decode.keys_per_batch",
        resolve_int(&root, "attention_decode", "keys_per_batch"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_DECODE_KEYS_PER_BATCH: u64 = {attention_decode_keys_per_batch};\n"
    ));
    let attention_decode_keys_per_simdgroup = require_nonzero(
        "attention_decode.keys_per_simdgroup",
        resolve_int(&root, "attention_decode", "keys_per_simdgroup"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_DECODE_KEYS_PER_SIMDGROUP: u64 = {attention_decode_keys_per_simdgroup};\n"
    ));
    let attention_decode_simdgroups_max = require_power_of_two_le_32(
        "attention_decode.simdgroups_max",
        require_nonzero(
            "attention_decode.simdgroups_max",
            resolve_int(&root, "attention_decode", "simdgroups_max"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_DECODE_SIMDGROUPS_MAX: u64 = {attention_decode_simdgroups_max};\n"
    ));
    let attention_decode_index_bits = require_index_bits(
        "attention_decode.index_bits",
        resolve_int(&root, "attention_decode", "index_bits"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_DECODE_INDEX_BITS: u64 = {attention_decode_index_bits};\n"
    ));

    let attention_rows_keys_per_block = require_multiple_of_thirty_two(
        "attention_rows.keys_per_block",
        require_nonzero(
            "attention_rows.keys_per_block",
            resolve_int(&root, "attention_rows", "keys_per_block"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_KEYS_PER_BLOCK: u64 = {attention_rows_keys_per_block};\n"
    ));
    let attention_rows_head_dims_per_simdgroup = require_multiple_of_eight(
        "attention_rows.head_dims_per_simdgroup",
        require_nonzero(
            "attention_rows.head_dims_per_simdgroup",
            resolve_int(&root, "attention_rows", "head_dims_per_simdgroup"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_HEAD_DIMS_PER_SIMDGROUP: u64 = {attention_rows_head_dims_per_simdgroup};\n"
    ));
    let attention_rows_mma_min_query_rows = require_at_least(
        "attention_rows.mma_min_query_rows",
        2,
        resolve_int(&root, "attention_rows", "mma_min_query_rows"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_MMA_MIN_QUERY_ROWS: u64 = {attention_rows_mma_min_query_rows};\n"
    ));
    let attention_rows_keys_per_split = require_multiple_of_eight(
        "attention_rows.keys_per_split",
        require_nonzero(
            "attention_rows.keys_per_split",
            resolve_int(&root, "attention_rows", "keys_per_split"),
        ),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_KEYS_PER_SPLIT: u64 = {attention_rows_keys_per_split};\n"
    ));
    let attention_rows_max_staged_query_bytes = require_nonneg(
        "attention_rows.max_staged_query_bytes",
        resolve_int(&root, "attention_rows", "max_staged_query_bytes"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_MAX_STAGED_QUERY_BYTES: u64 = {attention_rows_max_staged_query_bytes};\n"
    ));
    let attention_rows_min_simdgroups = require_nonzero(
        "attention_rows.min_simdgroups",
        resolve_int(&root, "attention_rows", "min_simdgroups"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_MIN_SIMDGROUPS: u64 = {attention_rows_min_simdgroups};\n"
    ));
    let attention_rows_mma_half =
        match resolve_str(&root, "attention_rows", "mma_precision").as_str() {
            "float" => false,
            "half" => true,
            other => {
                panic!("attention_rows.mma_precision must be \"float\" or \"half\", got {other:?}")
            }
        };
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_MMA_HALF: bool = {attention_rows_mma_half};\n"
    ));
    let attention_rows_vector_blocks_per_tile = require_nonzero(
        "attention_rows.vector_blocks_per_tile",
        resolve_int(&root, "attention_rows", "vector_blocks_per_tile"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_VECTOR_BLOCKS_PER_TILE: u64 = {attention_rows_vector_blocks_per_tile};\n"
    ));
    let attention_rows_accumulator_fragments = require_nonzero(
        "attention_rows.accumulator_fragments",
        resolve_int(&root, "attention_rows", "accumulator_fragments"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_ACCUMULATOR_FRAGMENTS: u64 = {attention_rows_accumulator_fragments};\n"
    ));
    let attention_rows_target_simdgroups = require_nonzero(
        "attention_rows.target_simdgroups",
        resolve_int(&root, "attention_rows", "target_simdgroups"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_TARGET_SIMDGROUPS: u64 = {attention_rows_target_simdgroups};\n"
    ));
    let attention_rows_flash_simdgroups = require_nonzero(
        "attention_rows.flash_simdgroups",
        resolve_int(&root, "attention_rows", "flash_simdgroups"),
    );
    out.push_str(&format!(
        "pub const ATTENTION_ROWS_FLASH_SIMDGROUPS: u64 = {attention_rows_flash_simdgroups};\n"
    ));

    let workgroup_size = require_nonzero(
        "wgsl.workgroup_size",
        resolve_int(&root, "wgsl", "workgroup_size"),
    );
    out.push_str(&format!(
        "pub const WORKGROUP_SIZE: u32 = {workgroup_size};\n"
    ));

    if env::var_os("CARGO_FEATURE_METAL_PACKED_ROW_NSG2").is_some()
        || env::var_os("CARGO_FEATURE_METAL_Q4K_GGML_PORT").is_some()
    {
        let width = require_power_of_two_le_32(
            "packed_row_nsg.width",
            require_nonzero(
                "packed_row_nsg.width",
                resolve_int(&root, "packed_row_nsg", "width"),
            ),
        );
        out.push_str(&format!("pub const PACKED_ROW_NSG: usize = {width};\n"));
    }

    let os_headroom_bytes = require_nonzero(
        "load_time_fit.os_headroom_bytes",
        resolve_int(&root, "load_time_fit", "os_headroom_bytes"),
    );
    out.push_str(&format!(
        "pub const LOAD_TIME_FIT_OS_HEADROOM_BYTES: u64 = {os_headroom_bytes};\n"
    ));

    let arena_allowance_bytes = require_nonzero(
        "load_time_fit.arena_allowance_bytes",
        resolve_int(&root, "load_time_fit", "arena_allowance_bytes"),
    );
    out.push_str(&format!(
        "pub const LOAD_TIME_FIT_ARENA_ALLOWANCE_BYTES: u64 = {arena_allowance_bytes};\n"
    ));

    let arena_bytes_per_prefill_row = require_nonneg(
        "load_time_fit.arena_bytes_per_prefill_row",
        resolve_int(&root, "load_time_fit", "arena_bytes_per_prefill_row"),
    );
    out.push_str(&format!(
        "pub const LOAD_TIME_FIT_ARENA_BYTES_PER_PREFILL_ROW: u64 = {arena_bytes_per_prefill_row};\n"
    ));

    let kv_window_compaction_granule_rows = require_nonzero(
        "kv_window.compaction_granule_rows",
        resolve_int(&root, "kv_window", "compaction_granule_rows"),
    );
    out.push_str(&format!(
        "pub const KV_WINDOW_COMPACTION_GRANULE_ROWS: u64 = {kv_window_compaction_granule_rows};\n"
    ));

    let selection_top_fraction_min_rows = require_nonzero(
        "selection.top_fraction_min_rows",
        resolve_int(&root, "selection", "top_fraction_min_rows"),
    );
    out.push_str(&format!(
        "pub const SELECTION_TOP_FRACTION_MIN_ROWS: u64 = {selection_top_fraction_min_rows};\n"
    ));

    for (key, name) in [
        ("cpu_workers", "RUNTIME_CPU_WORKERS"),
        ("independent_ops", "RUNTIME_INDEPENDENT_OPS"),
        ("parallel_sequences", "RUNTIME_PARALLEL_SEQUENCES"),
        ("max_in_flight", "RUNTIME_MAX_IN_FLIGHT"),
    ] {
        let value = require_nonzero(
            &format!("runtime.{key}"),
            resolve_int(&root, "runtime", key),
        );
        let value = u16::try_from(value).unwrap_or_else(|_| panic!("runtime.{key} must fit u16"));
        out.push_str(&format!("pub const {name}: u16 = {value};\n"));
    }

    let warmup_runs = require_nonzero(
        "runtime.warmup_runs",
        resolve_int(&root, "runtime", "warmup_runs"),
    );
    let warmup_runs =
        u16::try_from(warmup_runs).unwrap_or_else(|_| panic!("runtime.warmup_runs must fit u16"));
    out.push_str(&format!(
        "pub const RUNTIME_WARMUP_RUNS: u16 = {warmup_runs};\n"
    ));

    let measurement_runs = resolve_int(&root, "runtime", "measurement_runs");
    assert!(
        measurement_runs >= 3,
        "runtime.measurement_runs must be at least three for measured selection; got {measurement_runs}"
    );
    let measurement_runs = u16::try_from(measurement_runs)
        .unwrap_or_else(|_| panic!("runtime.measurement_runs must fit u16"));
    out.push_str(&format!(
        "pub const RUNTIME_MEASUREMENT_RUNS: u16 = {measurement_runs};\n"
    ));

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
    let out_path = out_dir.join("omega_sized.rs");
    fs::write(&out_path, out).unwrap_or_else(|err| panic!("write {}: {err}", out_path.display()));
}
