use std::fs;
use std::path::{Path, PathBuf};

const BACKEND_DECISIONS: usize = 31;
const KERNEL_BODY_FILES: usize = 39;
const INFER_SITES: usize = 32;
const BIND_SITES: usize = 12;

const BACKEND_DECISIONS_TARGET: usize = 0;
const KERNEL_BODY_FILES_TARGET: usize = 0;
const INFER_SITES_TARGET: usize = 1;
const BIND_SITES_TARGET: usize = 1;

const MSL_EMIT: &str = "omega/src/msl/emit_and_classify.rs";
const BACKEND_RS: &str = "omega/src/backend.rs";
const ARENA_PLAN: &str = "omega/src/metal/device_buffers_arena_plan.rs";
const BLOCK_QUANTIZE: &str = "omega/src/cuda/block_quantize.rs";
const WAVEFRONT: &str = "omega/src/metal/wavefront_schedule.rs";

struct DecisionSite {
    tasks_id: &'static str,
    paths: &'static [&'static str],
    needle: &'static str,
}

const fn site(
    tasks_id: &'static str,
    paths: &'static [&'static str],
    needle: &'static str,
) -> DecisionSite {
    DecisionSite {
        tasks_id,
        paths,
        needle,
    }
}

const DECISION_SITES: [DecisionSite; 31] = [
    site("2.4", &[MSL_EMIT], "fn classify_tiled_gemm("),
    site("2.4", &[MSL_EMIT], "fn tiled_gemm_block("),
    site("2.4", &[MSL_EMIT], "fn classify_dense_batched_gemm("),
    site("2.4", &[MSL_EMIT], "fn dense_batched_gemm_block("),
    site(
        "2.4.3",
        &["omega/src/msl/kernel_types_identity.rs"],
        "fn tiled_gemm_codec_disabled(",
    ),
    site(
        "2.4",
        &["omega/src/cuda/mma_gemm.rs"],
        "fn mma_gemm_plan_for(",
    ),
    site(
        "2.4",
        &["omega/src/cuda/int8_gemm.rs"],
        "fn int8_gemm_plan(",
    ),
    site("2.4", &["omega/src/cuda/row_tile.rs"], "fn row_tile_axis("),
    site(
        "2.4",
        &["omega/src/cuda/grouped_gemm.rs"],
        "fn grouped_gemm_plan(",
    ),
    site("2.3", &[MSL_EMIT], "fn packed_row_block("),
    site(
        "2.3",
        &["omega/src/msl/packed_row_blocked_ggml.rs"],
        "enum PackedBodySelect",
    ),
    site("2.3", &[MSL_EMIT], "fn packed_row_geometry("),
    site(
        "2.3",
        &["omega/src/cuda/staged_matvec.rs"],
        "fn staged_matvec_plan(",
    ),
    site("2.5", &[MSL_EMIT], "fn grid_spec_with_tile_height("),
    site("2.5", &[MSL_EMIT], "fn metal_specialization("),
    site("2.5", &["omega/src/cuda.rs"], "fn extent_fields("),
    site("2.6", &[MSL_EMIT], "fn effective_attention_row_schedule("),
    site("2.6", &[BACKEND_RS, ARENA_PLAN], "fn set_dispatch_type("),
    site(
        "2.6",
        &[BACKEND_RS, ARENA_PLAN],
        "fn set_attention_variant(",
    ),
    site(
        "2.6",
        &[BACKEND_RS, ARENA_PLAN],
        "fn set_command_buffer_chunks(",
    ),
    site("2.7", &[MSL_EMIT], "fn q4_0_multi_row_hoist_active("),
    site(
        "2.7",
        &["omega/src/msl/index_narrowing.rs"],
        "fn index_family(",
    ),
    site("2.8", &[BLOCK_QUANTIZE], "fn block_quantize_groups("),
    site("2.8", &[BLOCK_QUANTIZE], "fn block_quantize_grid("),
    site("2.8", &[BLOCK_QUANTIZE], "fn render_block_quantize("),
    site("2.9", &[WAVEFRONT], "fn wavefront_schedule("),
    site("2.1", &[MSL_EMIT], "fn reduce_is_cooperative_dispatch("),
    site(
        "2.10",
        &["proxima-tensor/src/cpu/run_reduce_scan.rs"],
        "fn run_reduce_quantized<",
    ),
    site(
        "2.10",
        &["proxima-tensor/src/cpu/elementwise_matmul.rs"],
        "fn dot_fn_for(",
    ),
    site(
        "2.10",
        &["proxima-tensor/src/cpu/gemm_q8k.rs"],
        "fn fused_quant_dot(",
    ),
    site(
        "2.10",
        &["proxima-tensor/src/cpu/gemm_q8_0_act.rs"],
        "fn activation_dot_for(",
    ),
];

const KERNEL_TOKENS: [&str; 19] = [
    "kernel void",
    "__global__",
    "@compute",
    "threadgroup_barrier",
    "simdgroup_float",
    "simdgroup_half",
    "simdgroup_bfloat",
    "simdgroup_multiply",
    "simdgroup_load",
    "simdgroup_store",
    "__syncthreads",
    "__shared__",
    "var<workgroup>",
    "workgroupBarrier",
    "simd_sum",
    "__shfl",
    "[[thread_position",
    "[[threadgroup_position",
    "__device__",
];

const FRAGMENT_PREFIX: &str = "simdgroup_";
const FRAGMENT_SUFFIX: &str = "8x8";

const KERNEL_BODY_EXCLUSIONS: [&str; 4] = [
    "omega/src/msl/dialect.rs",
    "omega/src/backend/cuda/dialect.rs",
    "omega/src/metal/dispatch_timed_and_classify.rs",
    "omega/src/metal/pipeline_buffers_upload.rs",
];

const INFER_FILE_EXCLUSIONS: [&str; 4] = [
    "omega/src/cpu_bind_differential",
    "omega/src/msl/golden_support.rs",
    "omega/src/int8_emit_snapshot.rs",
    "proxima-model-interop/src/inferred_profile.rs",
];

const BIND_FILE_EXCLUSIONS: [&str; 5] = [
    "omega/src/bind_plan.rs",
    "proxima-tensor/src/bind/",
    "omega/src/cpu_bind_differential",
    "omega/src/msl/golden_support.rs",
    "omega/src/int8_emit_snapshot.rs",
];

const BIND_CALLS: [&str; 14] = [
    "bind_plan",
    "bind_lowered",
    "bind_and_lower",
    "lower_for",
    "bind_step_ops",
    "bind_with_fusion_and_leaf_formats",
    "bind_with_fusion_for",
    "bind_with_fusion",
    "bind_with_leaf_formats",
    "bind_without_reduce_epilogue_fusion",
    "bind_unfused",
    "bind_with_top_fraction",
    "bind_with_top_fraction_and_leaf_formats",
    "bind::bind",
];

const LIBRARY_CRATES: [&str; 10] = [
    "omega",
    "proxima-tensor",
    "proxima-model-interop",
    "proxima-mil",
    "proxima-autograd",
    "proxima-numeric",
    "proxima-gguf",
    "proxima-mlir",
    "proxima-onnx",
    "proxima-safetensors",
];

const SKIPPED_DIRS: [&str; 5] = ["tests", "specs", "examples", "benches", "node_modules"];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn read_relative(relative: &str) -> String {
    let path = workspace_root().join(relative);
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn skip_dir(name: &str) -> bool {
    name.starts_with('.') || name.starts_with("target") || SKIPPED_DIRS.contains(&name)
}

fn collect_rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
    let entries =
        fs::read_dir(dir).unwrap_or_else(|error| panic!("list {}: {error}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() && !skip_dir(&name) {
            collect_rust_files(&path, found);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            found.push(path);
        }
    }
}

fn library_files(under: &str) -> Vec<String> {
    let root = workspace_root();
    let mut found = Vec::new();
    collect_rust_files(&root.join(under), &mut found);
    let mut relatives: Vec<String> = found
        .iter()
        .filter_map(|path| path.strip_prefix(&root).ok())
        .map(|path| path.to_string_lossy().into_owned())
        .filter(|path| !file_name(path).contains("test"))
        .collect();
    relatives.sort();
    relatives
}

fn file_name(relative: &str) -> &str {
    relative.rsplit('/').next().unwrap_or(relative)
}

fn is_module_item(line: &str) -> bool {
    let trimmed = line.trim_start();
    let item = trimmed.strip_prefix("pub").map_or(trimmed, str::trim_start);
    let item = item
        .strip_prefix("(crate)")
        .or_else(|| item.strip_prefix("(super)"))
        .map_or(item, str::trim_start);
    item.starts_with("mod ")
}

fn is_test_cfg(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("#[cfg(")
        && !trimmed.contains("not(")
        && trimmed
            .split(|ch: char| !is_ident_char(ch))
            .any(|word| word == "test")
}

fn char_literal_len(chars: &[char], at: usize) -> usize {
    if chars.get(at + 1) == Some(&'\\') {
        let close = chars[at + 2..].iter().position(|&ch| ch == '\'');
        return close.map_or(1, |offset| offset + 3);
    }
    if chars.get(at + 2) == Some(&'\'') {
        3
    } else {
        1
    }
}

fn brace_delta(line: &str, in_string: &mut bool) -> i32 {
    let chars: Vec<char> = line.chars().collect();
    let mut delta = 0;
    let mut at = 0;
    while at < chars.len() {
        let ch = chars[at];
        if *in_string {
            match ch {
                '\\' => at += 1,
                '"' => *in_string = false,
                _ => {}
            }
        } else {
            match ch {
                '"' => *in_string = true,
                '/' if chars.get(at + 1) == Some(&'/') => break,
                '\'' => at += char_literal_len(&chars, at) - 1,
                '{' => delta += 1,
                '}' => delta -= 1,
                _ => {}
            }
        }
        at += 1;
    }
    delta
}

fn module_end(lines: &[&str], module_line: usize) -> usize {
    if lines[module_line].trim_end().ends_with(';') {
        return module_line;
    }
    let mut in_string = false;
    let mut depth = 0;
    let mut opened = false;
    for (index, line) in lines.iter().enumerate().skip(module_line) {
        depth += brace_delta(line, &mut in_string);
        opened |= depth > 0;
        if opened && depth <= 0 {
            return index;
        }
    }
    lines.len() - 1
}

fn attribute_end(lines: &[&str], start: usize) -> usize {
    if !lines[start].trim_start().starts_with("#[cfg(") {
        return start;
    }
    (start..lines.len())
        .find(|&at| lines[at].trim_end().ends_with(']'))
        .unwrap_or(start)
}

fn test_ranges(lines: &[&str]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let attribute_last = attribute_end(lines, index);
        let attribute = lines[index..=attribute_last].join(" ");
        let module_line = is_test_cfg(&attribute)
            .then(|| {
                (attribute_last + 1..lines.len().min(attribute_last + 4))
                    .find(|&at| is_module_item(lines[at]))
            })
            .flatten();
        match module_line {
            Some(found) => {
                let end = module_end(lines, found);
                ranges.push((index, end));
                index = end + 1;
            }
            None => index += 1,
        }
    }
    ranges
}

fn code_lines(text: &str) -> Vec<(usize, &str)> {
    let lines: Vec<&str> = text.lines().collect();
    let ranges = test_ranges(&lines);
    lines
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            !ranges
                .iter()
                .any(|(from, to)| (*from..=*to).contains(index))
        })
        .filter(|(_, line)| !line.trim_start().starts_with("//"))
        .map(|(index, line)| (index + 1, *line))
        .collect()
}

fn excluded(relative: &str, exclusions: &[&str]) -> bool {
    exclusions.iter().any(|prefix| relative.starts_with(prefix))
}

fn is_fragment_name_char(ch: char) -> bool {
    ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '_' | '{' | '}')
}

fn spells_matrix_fragment(line: &str) -> bool {
    line.match_indices(FRAGMENT_PREFIX).any(|(start, marker)| {
        let run: String = line[start + marker.len()..]
            .chars()
            .take_while(|&ch| is_fragment_name_char(ch))
            .collect();
        run.contains(FRAGMENT_SUFFIX)
    })
}

fn writes_kernel_text(line: &str) -> bool {
    KERNEL_TOKENS.iter().any(|token| line.contains(token)) || spells_matrix_fragment(line)
}

fn kernel_body_files() -> (usize, Vec<String>) {
    let files: Vec<String> = library_files("omega/src")
        .into_iter()
        .filter(|path| !path.starts_with("omega/src/render/"))
        .collect();
    let members = files
        .iter()
        .filter(|path| !excluded(path, &KERNEL_BODY_EXCLUSIONS))
        .filter(|path| {
            code_lines(&read_relative(path))
                .iter()
                .any(|(_, line)| writes_kernel_text(line))
        })
        .cloned()
        .collect();
    (files.len(), members)
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn calls_named(line: &str, name: &str) -> bool {
    let call = format!("{name}(");
    line.match_indices(&call)
        .any(|(start, _)| !line[..start].chars().next_back().is_some_and(is_ident_char))
}

fn is_definition(line: &str, name: &str) -> bool {
    line.contains(&format!("fn {name}"))
}

fn site_lines(path: &str, names: &[&str]) -> Vec<String> {
    code_lines(&read_relative(path))
        .into_iter()
        .filter(|(_, line)| {
            names
                .iter()
                .any(|name| calls_named(line, name) && !is_definition(line, name))
        })
        .map(|(number, _)| format!("{path}:{number}"))
        .collect()
}

fn call_sites(names: &[&str], exclusions: &[&str]) -> (usize, Vec<String>) {
    let files: Vec<String> = LIBRARY_CRATES
        .iter()
        .filter(|krate| workspace_root().join(krate).is_dir())
        .flat_map(|krate| library_files(&format!("{krate}/src")))
        .filter(|path| !excluded(path, exclusions))
        .collect();
    let sites = files
        .iter()
        .flat_map(|path| site_lines(path, names))
        .collect();
    (files.len(), sites)
}

fn live_decisions() -> Vec<String> {
    DECISION_SITES
        .iter()
        .filter(|row| {
            row.paths
                .iter()
                .any(|path| read_relative(path).contains(row.needle))
        })
        .map(|row| format!("{} {} {}", row.tasks_id, row.paths.join("+"), row.needle))
        .collect()
}

#[test]
fn schedule_decisions_living_in_backends_match_the_recorded_count() {
    let live = live_decisions();

    assert!(!DECISION_SITES.is_empty(), "decision table has rows");
    assert_eq!(
        live.len(),
        BACKEND_DECISIONS,
        "live backend decisions (lower BACKEND_DECISIONS when a slice removes one):\n{}",
        live.join("\n")
    );
}

#[test]
fn kernel_body_text_outside_render_matches_the_recorded_file_count() {
    let (scanned, members) = kernel_body_files();

    assert!(scanned > 0, "omega/src scan found rust files");
    assert_eq!(
        members.len(),
        KERNEL_BODY_FILES,
        "backend files writing kernel text (lower KERNEL_BODY_FILES when a slice removes one):\n{}",
        members.join("\n")
    );
}

#[test]
fn shape_inference_call_sites_match_the_recorded_count() {
    let (scanned, sites) = call_sites(&["infer"], &INFER_FILE_EXCLUSIONS);

    assert!(scanned > 0, "library scan found rust files");
    assert_eq!(
        sites.len(),
        INFER_SITES,
        "non-test infer call sites (lower INFER_SITES when a slice removes one):\n{}",
        sites.join("\n")
    );
}

#[test]
fn graph_bind_call_sites_outside_the_stage_match_the_recorded_count() {
    let (scanned, sites) = call_sites(&BIND_CALLS, &BIND_FILE_EXCLUSIONS);

    assert!(scanned > 0, "library scan found rust files");
    assert_eq!(
        sites.len(),
        BIND_SITES,
        "non-test graph bind call sites (lower BIND_SITES when a slice removes one):\n{}",
        sites.join("\n")
    );
}

#[test]
fn recorded_counts_have_not_fallen_below_their_phase_5_targets() {
    let recorded = [
        BACKEND_DECISIONS,
        KERNEL_BODY_FILES,
        INFER_SITES,
        BIND_SITES,
    ];
    let targets = [
        BACKEND_DECISIONS_TARGET,
        KERNEL_BODY_FILES_TARGET,
        INFER_SITES_TARGET,
        BIND_SITES_TARGET,
    ];

    assert_eq!(
        targets,
        [0, 0, 1, 1],
        "phase 5 ends at zero decisions, zero kernel-body files, one infer, one bind"
    );
    assert!(
        recorded
            .iter()
            .zip(targets)
            .all(|(count, target)| *count >= target),
        "a recorded count below its target means the target moved"
    );
}
