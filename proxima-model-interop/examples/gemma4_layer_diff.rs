//! Per-layer comparison of proxima's one-shot forward against a
//! `llama-eval-callback` dump of the same prompt on the same GGUF. The forward
//! runs on the platform's GPU driver; `--engine cpu` runs the CPU evaluator.
//!
//! `--list-nodes <file>` writes `id kind name description` for every node of
//! the loaded forward program and stops, so a caller can pick the nodes that
//! match llama's named tensors. Otherwise `--nodes <id:label,...>` evaluates
//! those nodes through [`LoadedModel::forward_node_values_on_backend`] and sets
//! each next to the llama tensor named by its label (`l_out-3`), using the
//! tensor's `sum =` line and its printed values placed at their flat index.
//! `--stepwise` instead captures one position per prompt token through the
//! cached decode loop ([`LoadedModel::forward_cached_node_values_on_backend`]),
//! which is what a program that declares `single_position_step` requires.
//! The KV cache formats come from `ServingSettings` as configured: set
//! `PROXIMA_SERVING_KV_CACHE_KEY_QUANT` / `..._VALUE_QUANT` to choose them.
//!
//! `cargo run --release --example gemma4_layer_diff --features std -- \
//!    --model <gguf> --prompt <text> --llama-dump <stdout of llama-eval-callback> \
//!    --nodes 123:l_out-0,456:l_out-1 --out <json>`

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;

use conflaguration::Settings;
use proxima_gguf::parse_complete;
use proxima_model_interop::{
    GPU_LAYERS_ALL, LoadedModel, PromptCacheConfig, ServingConfig, ServingSettings,
    WeightPrecisionRule,
};
use proxima_tensor::op::NodeId;
use serde_json::{Value, json};

struct LlamaTensor {
    sum: f64,
    shape: [usize; 4],
    rows: Vec<Vec<f64>>,
}

impl LlamaTensor {
    fn empty(shape: [usize; 4]) -> Self {
        Self {
            sum: 0.0,
            shape,
            rows: Vec::new(),
        }
    }

    fn element_count(&self) -> usize {
        let mut count = 1;
        for extent in self.shape {
            count *= extent;
        }
        count
    }
}

fn parse_row(line: &str) -> Vec<f64> {
    line.trim()
        .trim_start_matches('[')
        .trim_end_matches(',')
        .trim_end_matches(']')
        .split(',')
        .filter_map(|cell| cell.trim().parse::<f64>().ok())
        .collect()
}

fn parse_shape(line: &str) -> Option<[usize; 4]> {
    let inner = line
        .rsplit_once('=')?
        .1
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?;
    let dims: Vec<usize> = inner
        .split(',')
        .filter_map(|dim| dim.trim().parse().ok())
        .collect();
    (dims.len() == 4).then(|| [dims[0], dims[1], dims[2], dims[3]])
}

fn parse_sum<T: std::str::FromStr>(line: &str) -> Option<T> {
    line.trim_start()
        .trim_start_matches("sum =")
        .trim()
        .parse()
        .ok()
}

fn finish_tensor(
    tensors: &mut BTreeMap<String, Vec<LlamaTensor>>,
    current: &mut Option<(String, LlamaTensor)>,
    line: &str,
) {
    let Some((name, mut tensor)) = current.take() else {
        return;
    };
    tensor.sum = parse_sum(line.trim_start()).unwrap_or(f64::NAN);
    tensors.entry(name).or_default().push(tensor);
}

fn parse_llama_dump(text: &str) -> BTreeMap<String, Vec<LlamaTensor>> {
    let mut tensors = BTreeMap::new();
    let mut current: Option<(String, LlamaTensor)> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("common_debug_cb_eval:") {
            let name = rest.split('=').next().unwrap_or("").trim().to_owned();
            current = parse_shape(line).map(|shape| (name, LlamaTensor::empty(shape)));
        } else if line.trim_start().starts_with("sum =") {
            finish_tensor(&mut tensors, &mut current, line);
        } else if let Some((_, tensor)) = current.as_mut() {
            let trimmed = line.trim_start();
            if trimmed.starts_with('[') && trimmed.ends_with("],") && trimmed.len() > 2 {
                tensor.rows.push(parse_row(trimmed));
            }
        }
    }
    tensors
}

fn printed_indices(extent: usize) -> Vec<usize> {
    if extent > 6 {
        vec![0, 1, 2, extent - 3, extent - 2, extent - 1]
    } else {
        (0..extent).collect()
    }
}

#[cfg(test)]
fn printed_with_elision(extent: usize) -> Vec<Option<usize>> {
    let mut tokens = Vec::new();
    let mut previous: Option<usize> = None;
    for index in printed_indices(extent) {
        if previous.is_some_and(|last| last + 1 != index) {
            tokens.push(None);
        }
        tokens.push(Some(index));
        previous = Some(index);
    }
    tokens
}

fn printed_positions(shape: [usize; 4]) -> impl Iterator<Item = (usize, usize, usize)> {
    let [_, ne1, ne2, ne3] = shape;
    (0..ne3).flat_map(move |i3| {
        printed_indices(ne2)
            .into_iter()
            .flat_map(move |i2| printed_indices(ne1).into_iter().map(move |i1| (i3, i2, i1)))
    })
}

fn printed_value_flat_index(shape: [usize; 4], index: [usize; 4]) -> usize {
    let [ne0, ne1, ne2, _] = shape;
    let [i0, i1, i2, i3] = index;
    ((i3 * ne2 + i2) * ne1 + i1) * ne0 + i0
}

fn push_printed_row<T: Copy>(
    printed: &mut Vec<([usize; 4], T)>,
    row: impl Iterator<Item = T>,
    [i1, i2, i3]: [usize; 3],
    columns: &[usize],
) {
    for (i0, value) in columns.iter().zip(row) {
        printed.push(([*i0, i1, i2, i3], value));
    }
}

fn printed_values(tensor: &LlamaTensor) -> Vec<([usize; 4], f64)> {
    let columns = printed_indices(tensor.shape[0]);
    let mut printed = Vec::new();
    let mut rows = tensor.rows.iter();
    for (i3, i2, i1) in printed_positions(tensor.shape) {
        let Some(row) = rows.next() else {
            return printed;
        };
        push_printed_row(&mut printed, row.iter().copied(), [i1, i2, i3], &columns);
    }
    printed
}

#[cfg(test)]
fn dump_header(name: &str, shape: [usize; 4]) -> String {
    let dimensions: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!(
        "common_debug_cb_eval: {name} = {{{}}}\n",
        dimensions.join(", ")
    )
}

#[cfg(test)]
fn render_row<T: std::fmt::Display>(row: &[T], extent: usize) -> String {
    let mut cells = Vec::new();
    let mut values = row.iter();
    for slot in printed_with_elision(extent) {
        match slot {
            None => cells.push("   ...".to_owned()),
            Some(_) => cells.push(format!(
                "{:12.4}",
                values.next().expect("a printed value per slot")
            )),
        }
    }
    format!("            [{},  ],\n", cells.join(", "))
}

#[cfg(test)]
fn render_rows<'a, T: std::fmt::Display + 'a>(
    mut rows: impl Iterator<Item = &'a [T]>,
    ne0: usize,
    ne1: usize,
) -> String {
    let mut text = String::from("        [\n");
    for slot in printed_with_elision(ne1) {
        match slot {
            None => text.push_str("                ..., \n"),
            Some(_) => {
                let row = rows.next().expect("a row per printed pair");
                text.push_str(&render_row(row, ne0));
            }
        }
    }
    text.push_str("        ],\n");
    text
}

#[cfg(test)]
fn render_block<'a, T: std::fmt::Display + 'a>(
    mut rows: impl Iterator<Item = &'a [T]>,
    shape: [usize; 4],
) -> String {
    let [ne0, ne1, ne2, _] = shape;
    let mut text = String::new();
    for slot in printed_with_elision(ne2) {
        match slot {
            None => text.push_str("            ..., \n"),
            Some(_) => text.push_str(&render_rows(rows.by_ref(), ne0, ne1)),
        }
    }
    text
}

#[cfg(test)]
fn render_oracle_dump(name: &str, tensor: &LlamaTensor) -> String {
    let mut text = dump_header(name, tensor.shape);
    let mut rows = tensor.rows.iter().map(Vec::as_slice);
    for _i3 in 0..tensor.shape[3] {
        text.push_str("    [\n");
        text.push_str(&render_block(rows.by_ref(), tensor.shape));
        text.push_str("    ]\n");
        text.push_str(&format!("    sum = {}\n", tensor.sum));
    }
    text
}

fn step_len<T>(steps: &[Vec<Vec<T>>], node_index: usize) -> usize {
    steps
        .first()
        .and_then(|step| step.get(node_index))
        .map_or(0, Vec::len)
}

fn concatenated_steps<T: Copy>(steps: &[Vec<Vec<T>>], node_index: usize) -> Vec<T> {
    steps
        .iter()
        .filter_map(|step| step.get(node_index))
        .flat_map(|values| values.iter().copied())
        .collect()
}

fn last_step<T: Copy>(steps: &[Vec<Vec<T>>], node_index: usize) -> Vec<T> {
    steps
        .last()
        .and_then(|step| step.get(node_index))
        .cloned()
        .unwrap_or_default()
}

fn prompt_step_values<T: Copy>(
    steps: &[Vec<Vec<T>>],
    node_index: usize,
    oracle_count: Option<usize>,
) -> (Vec<T>, Option<(usize, usize)>) {
    let per_step = step_len(steps, node_index);
    let concatenated = concatenated_steps(steps, node_index);
    match oracle_count {
        Some(count) if count == per_step => (last_step(steps, node_index), None),
        Some(count) if count != concatenated.len() => {
            let actual = concatenated.len();
            (concatenated, Some((count, actual)))
        }
        _ => (concatenated, None),
    }
}

fn parse_flags() -> (BTreeMap<String, String>, bool) {
    let mut values = BTreeMap::new();
    let mut stepwise = false;
    let mut tokens = std::env::args().skip(1);
    while let Some(flag) = tokens.next() {
        if flag == "--stepwise" {
            stepwise = true;
            continue;
        }
        values.insert(
            flag.clone(),
            tokens
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value")),
        );
    }
    (values, stepwise)
}

fn engine_gpu_layers(values: &BTreeMap<String, String>) -> i32 {
    if values.get("--engine").is_some_and(|name| name == "cpu") {
        0
    } else {
        GPU_LAYERS_ALL
    }
}

fn node_line(model: &LoadedModel, index: usize) -> String {
    let node = NodeId(u32::try_from(index).expect("node id fits u32"));
    let description: String = model.node_description(node).chars().take(300).collect();
    let dependencies: Vec<u32> = model
        .node_dependencies(node)
        .iter()
        .map(|dep| dep.0)
        .collect();
    format!(
        "{index}\t{}\t{:?}\t{:?}\t{description}",
        model.node_kind(node),
        model.node_name(node),
        dependencies,
    )
}

fn list_nodes(model: &LoadedModel, path: &str) {
    let mut out = File::create(path).expect("create listing");
    for index in 0..model.node_count() {
        writeln!(out, "{}", node_line(model, index)).expect("write listing");
    }
    println!("listed {} nodes", model.node_count());
}

fn selected_nodes(model: &LoadedModel, values: &BTreeMap<String, String>) -> Vec<(u32, String)> {
    let mut nodes = layer_output_nodes(model);
    if let Some(extra) = values.get("--nodes") {
        nodes.extend(extra.split(',').map(|pair| {
            let (id, label) = pair.split_once(':').expect("id:label");
            (id.parse().expect("node id"), label.to_owned())
        }));
    }
    nodes
}

fn serving_config<'a>(
    model_path: &'a str,
    settings: &'a ServingSettings,
    weight_precision: &'a [WeightPrecisionRule<'a>],
    gpu_layers: i32,
) -> ServingConfig<'a> {
    ServingConfig {
        model_path,
        gpu_layers,
        prompt_cache: PromptCacheConfig::off(),
        ..settings.as_serving_config(weight_precision)
    }
}

fn required(values: &BTreeMap<String, String>, flag: &str) -> String {
    values
        .get(flag)
        .unwrap_or_else(|| panic!("missing {flag}"))
        .clone()
}

fn compare_if_requested(values: &BTreeMap<String, String>) -> bool {
    let Some(other) = values.get("--other-dump") else {
        return false;
    };
    let first = required(values, "--llama-dump");
    let out = required(values, "--out");
    compare_dumps(&first, other, &out);
    true
}

fn llama_dump(values: &BTreeMap<String, String>) -> BTreeMap<String, Vec<LlamaTensor>> {
    let path = required(values, "--llama-dump");
    let text = std::fs::read_to_string(path).expect("read dump");
    parse_llama_dump(&text)
}

fn write_out(values: &BTreeMap<String, String>, records: &[Value]) {
    let rendered = serde_json::to_string_pretty(records).expect("render");
    let path = required(values, "--out");
    std::fs::write(path, &rendered).expect("write out");
}

fn main() {
    let (values, stepwise) = parse_flags();
    if compare_if_requested(&values) {
        return;
    }
    let model_path = required(&values, "--model");
    let file = File::open(&model_path).expect("open model");
    let mapping = unsafe { memmap2::Mmap::map(&file) }.expect("mmap model");
    let parsed = parse_complete(&mapping).expect("parse gguf header");
    let model = LoadedModel::load(&parsed, &mapping).expect("load model");
    if let Some(path) = values.get("--list-nodes") {
        list_nodes(&model, path);
        return;
    }
    let records = evaluate(&model, &values, stepwise, &model_path);
    write_out(&values, &records);
    records
        .iter()
        .for_each(|record| println!("{}", summary_line(record)));
}

fn evaluate(
    model: &LoadedModel,
    values: &BTreeMap<String, String>,
    stepwise: bool,
    model_path: &str,
) -> Vec<Value> {
    let prompt = required(values, "--prompt");
    let nodes = selected_nodes(model, values);
    let ids: Vec<NodeId> = nodes.iter().map(|(id, _)| NodeId(*id)).collect();
    let llama = llama_dump(values);
    let gpu_layers = engine_gpu_layers(values);
    if stepwise {
        stepwise_records(model, &prompt, &ids, &llama, &nodes, model_path, gpu_layers)
    } else {
        one_shot_records(model, &prompt, &ids, &llama, &nodes, gpu_layers)
    }
}

fn stepwise_records(
    model: &LoadedModel,
    prompt: &str,
    ids: &[NodeId],
    llama: &BTreeMap<String, Vec<LlamaTensor>>,
    nodes: &[(u32, String)],
    model_path: &str,
    gpu_layers: i32,
) -> Vec<Value> {
    let settings = ServingSettings::from_env().expect("PROXIMA_SERVING_* settings");
    let rules = settings
        .weight_precision_rules()
        .expect("PROXIMA_SERVING weight precision rules");
    let config = serving_config(model_path, &settings, &rules, gpu_layers);
    let steps = model
        .forward_cached_node_values_on_backend(prompt, ids, &config)
        .expect("forward_cached_node_values_on_backend");
    println!("stepwise captured {} prompt steps", steps.len());
    build_records(nodes, llama, Some(steps.as_slice()), None, compare_node)
}

fn one_shot_records(
    model: &LoadedModel,
    prompt: &str,
    ids: &[NodeId],
    llama: &BTreeMap<String, Vec<LlamaTensor>>,
    nodes: &[(u32, String)],
    gpu_layers: i32,
) -> Vec<Value> {
    let values = model
        .forward_node_values_on_backend(prompt, ids, gpu_layers)
        .expect("forward_node_values_on_backend");
    build_records(nodes, llama, None, Some(values.as_slice()), compare_node)
}

fn build_records<T: Copy>(
    nodes: &[(u32, String)],
    llama: &BTreeMap<String, Vec<LlamaTensor>>,
    steps: Option<&[Vec<Vec<T>>]>,
    one_shot: Option<&[Vec<T>]>,
    compare: impl Fn(u32, &str, &[T], Option<&LlamaTensor>) -> Value,
) -> Vec<Value> {
    nodes
        .iter()
        .enumerate()
        .map(|(node_index, (id, label))| {
            let oracle = llama.get(label).and_then(|entries| entries.last());
            let (selected, mismatch) = selected_values(steps, one_shot, node_index, oracle);
            with_mismatch(compare(*id, label, &selected, oracle), mismatch)
        })
        .collect()
}

fn with_mismatch(mut record: Value, mismatch: Option<(usize, usize)>) -> Value {
    if let Some((expected, actual)) = mismatch {
        record["shape_mismatch"] = json!(true);
        record["oracle_elements"] = json!(expected);
        record["proxima_elements"] = json!(actual);
    }
    record
}

fn selected_values<T: Copy>(
    steps: Option<&[Vec<Vec<T>>]>,
    one_shot: Option<&[Vec<T>]>,
    node_index: usize,
    oracle: Option<&LlamaTensor>,
) -> (Vec<T>, Option<(usize, usize)>) {
    if let Some(steps) = steps {
        prompt_step_values(steps, node_index, oracle.map(LlamaTensor::element_count))
    } else if let Some(values) = one_shot {
        (values[node_index].clone(), None)
    } else {
        (Vec::new(), None)
    }
}

fn summary_line(record: &Value) -> String {
    let [sum_rel_diff, max_abs_diff, max_oracle_scale] =
        ["sum_rel_diff", "max_abs_diff", "max_oracle_scale"]
            .map(|key| record[key].as_f64().unwrap_or(f64::NAN));
    format!(
        "{:<24} node {:>6} sum_rel_diff {:>12.3e} max_abs_diff {:>12.3e} max_oracle_scale {:>10.3e} worst_index {:?}",
        record["label"].as_str().unwrap_or("?"),
        record["node"],
        sum_rel_diff,
        max_abs_diff,
        max_oracle_scale,
        record["worst_index"],
    )
}

fn layer_output_nodes(model: &LoadedModel) -> Vec<(u32, String)> {
    (0..model.node_count())
        .filter_map(|index| {
            let node = NodeId(u32::try_from(index).expect("node id fits u32"));
            let name = model.node_name(node)?;
            let layer = name
                .strip_prefix("blk.")?
                .strip_suffix(".layer_output_scale.weight")?;
            Some((node.0 + 1, format!("l_out-{layer}")))
        })
        .collect()
}

fn merge(mut base: Value, other: Value) -> Value {
    if let (Value::Object(base), Value::Object(other)) = (&mut base, other) {
        base.extend(other);
    }
    base
}

fn compare_placement(data: &[f32], tensor: &LlamaTensor) -> Value {
    let mut placement = (0usize, 0.0, 0.0, [0usize; 4]);
    for (index, expected) in printed_values(tensor) {
        if let Some(actual) = data.get(printed_value_flat_index(tensor.shape, index)) {
            placement.0 += 1;
            placement.2 = expected.abs().max(placement.2);
            let difference = max_abs_difference(expected, (*actual).into());
            if difference > placement.1 {
                placement.1 = difference;
                placement.3 = index;
            }
        }
    }
    json!({
        "printed_values_compared": placement.0,
        "max_abs_diff": placement.1,
        "max_oracle_scale": placement.2,
        "worst_index": placement.3,
    })
}

fn compare_node(id: u32, label: &str, data: &[f32], llama: Option<&LlamaTensor>) -> Value {
    let proxima_sum: f64 = data.iter().copied().map(f64::from).sum();
    let base = json!({
        "node": id,
        "label": label,
        "proxima_len": data.len(),
        "proxima_sum": proxima_sum,
        "llama_sum": llama.map(|tensor| tensor.sum),
        "sum_rel_diff": llama.map(|tensor| (proxima_sum - tensor.sum) / tensor.sum.abs().max(1e-9)),
        "oracle_shape": llama.map(|tensor| tensor.shape),
    });
    match llama {
        Some(tensor) => merge(base, compare_placement(data, tensor)),
        None => base,
    }
}

fn max_abs_difference<T: Copy + PartialOrd + std::ops::Sub<Output = T>>(a: T, b: T) -> T {
    let forward = a - b;
    let backward = b - a;
    if forward < backward {
        backward
    } else {
        forward
    }
}

fn row_max_abs_diff<T>(expected: &[T], actual: &[T]) -> T
where
    T: Copy + PartialOrd + Default + std::ops::Sub<Output = T>,
{
    expected
        .iter()
        .copied()
        .zip(actual.iter().copied())
        .map(|(a, b)| max_abs_difference(a, b))
        .fold(
            T::default(),
            |best, value| {
                if value > best { value } else { best }
            },
        )
}

fn per_row_max_abs_diff<T>(expected: &[Vec<T>], actual: &[Vec<T>]) -> Vec<T>
where
    T: Copy + PartialOrd + Default + std::ops::Sub<Output = T>,
{
    expected
        .iter()
        .zip(actual)
        .map(|(left, right)| row_max_abs_diff(left, right))
        .collect()
}

fn layer_tensors<'a>(
    first: &'a BTreeMap<String, Vec<LlamaTensor>>,
    second: &'a BTreeMap<String, Vec<LlamaTensor>>,
    layer: usize,
) -> Option<(String, &'a LlamaTensor, &'a LlamaTensor)> {
    let label = format!("l_out-{layer}");
    let left = first.get(&label)?.last()?;
    let right = second.get(&label)?.last()?;
    Some((label, left, right))
}

fn compare_layer(
    first: &BTreeMap<String, Vec<LlamaTensor>>,
    second: &BTreeMap<String, Vec<LlamaTensor>>,
    layer: usize,
) -> Option<Value> {
    let (label, left, right) = layer_tensors(first, second, layer)?;
    let per_row = per_row_max_abs_diff(&left.rows, &right.rows);
    let corner = left.rows.last().zip(right.rows.last());
    let corner = corner.map(|(expected, actual)| row_max_abs_diff(expected, actual));
    Some(json!({
        "label": label,
        "row_corner_max_abs_diff": per_row,
        "first_sum": left.sum,
        "second_sum": right.sum,
        "sum_rel_diff": (right.sum - left.sum) / left.sum.abs().max(1e-9),
        "last_row_corner_max_abs_diff": corner,
    }))
}

fn compare_dumps(first_path: &str, second_path: &str, out_path: &str) {
    let first_text = std::fs::read_to_string(first_path).expect("read first dump");
    let second_text = std::fs::read_to_string(second_path).expect("read second dump");
    let first = parse_llama_dump(&first_text);
    let second = parse_llama_dump(&second_text);
    let records: Vec<Value> = (0..30)
        .filter_map(|layer| compare_layer(&first, &second, layer))
        .collect();
    let rendered = serde_json::to_string_pretty(&records).expect("render");
    std::fs::write(out_path, &rendered).expect("write out");
    println!("{rendered}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_as_value<T: From<u32>>(shape: [usize; 4], index: [usize; 4]) -> T {
        let flat = printed_value_flat_index(shape, index);
        let narrow = u32::try_from(flat).expect("flat index fits u32");
        T::from(narrow)
    }

    fn oracle_row<T: From<u32>>(shape: [usize; 4], [i1, i2, i3]: [usize; 3]) -> Vec<T> {
        printed_indices(shape[0])
            .into_iter()
            .map(|i0| flat_as_value(shape, [i0, i1, i2, i3]))
            .collect()
    }

    fn oracle_tensor(shape: [usize; 4]) -> LlamaTensor {
        let mut tensor = LlamaTensor::empty(shape);
        for i3 in 0..shape[3] {
            for i2 in printed_indices(shape[2]) {
                for i1 in printed_indices(shape[1]) {
                    tensor.rows.push(oracle_row(shape, [i1, i2, i3]));
                }
            }
        }
        tensor
    }

    #[test]
    fn printed_indices_follow_the_oracle_print_rule() {
        let small = printed_indices(4);
        let large = printed_indices(15);
        assert_eq!(small, vec![0, 1, 2, 3]);
        assert_eq!(large, vec![0, 1, 2, 12, 13, 14]);
    }

    #[test]
    fn a_printed_value_maps_to_its_flat_index() {
        let shape = [8, 15, 1, 1];
        let dump = render_oracle_dump("probe", &oracle_tensor(shape));
        let parsed = parse_llama_dump(&dump);
        let tensor = parsed
            .get("probe")
            .and_then(|entries| entries.first())
            .expect("one tensor");
        for (index, value) in printed_values(tensor) {
            let flat = printed_value_flat_index(shape, index);
            let expected = f64::from(u32::try_from(flat).expect("flat index fits u32"));
            assert_eq!(
                value, expected,
                "every printed value lands on its own index"
            );
        }
    }

    #[test]
    fn the_last_prompt_step_is_compared_when_the_oracle_holds_one_row() {
        let steps = [
            vec![vec![0.0, 0.0, 0.0, 0.0]],
            vec![vec![1.0, 1.0, 1.0, 1.0]],
            vec![vec![2.0, 2.0, 2.0, 2.0]],
        ];
        let (one_row, mismatch) = prompt_step_values(&steps, 0, Some(4));
        assert_eq!(one_row, vec![2.0, 2.0, 2.0, 2.0]);
        assert_eq!(mismatch, None);
        let (concatenated, mismatch) = prompt_step_values(&steps, 0, Some(12));
        assert_eq!(
            concatenated,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        );
        assert_eq!(mismatch, None);
    }
}
