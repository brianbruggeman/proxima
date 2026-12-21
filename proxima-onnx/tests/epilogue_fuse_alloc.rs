//! allocation-tracker measurement of the real mnist eval loop: since 4fb740150 the
//! CPU binder fuses epilogues into the reduce at bind time (7 of 7 reduces on
//! mnist), so the runtime hit counter reads 0 and the tripwire counts bound epilogues.
//! The total is not attributed to the kernel alone: `epilogue_fuse_plan` (`proxima-tensor/src/cpu/arena.rs:2690`)
//! rebuilds a `BTreeMap`/`BTreeSet` per call, so zero allocations is false; IMAGE_COUNT images follow one uncounted warm-up.

#![cfg(feature = "host-checkpoints")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use proxima_numeric::NumericPolicy;
use proxima_onnx::{lower::lower_graph, pipe::parse_complete};
use proxima_tensor::bind::LeafFormats;
use proxima_tensor::cpu::{
    StepOptions, bind_step_ops, epilogue_fuse_reset, epilogue_fuse_totals, evaluate_named,
};
use proxima_tensor::{BoundOp, BoundOpKind, Lowered, NodeId};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const MODEL_PATH_ENV: &str = "PROXIMA_MNIST_ONNX";
const DATASET_DIR_ENV: &str = "PROXIMA_MNIST_DIR";
const IMAGE_COUNT: usize = 120;

fn require_mnist_fixtures() -> PathBuf {
    let model_path = env::var(MODEL_PATH_ENV).unwrap_or_default();
    if !Path::new(&model_path).exists() {
        panic!("no host-local mnist.onnx checkout at ${MODEL_PATH_ENV} (unset or missing)");
    }
    let dataset_dir = env::var(DATASET_DIR_ENV).unwrap_or_default();
    let images_path = Path::new(&dataset_dir).join("test/t10k-images-idx3-ubyte");
    let labels_path = Path::new(&dataset_dir).join("test/t10k-labels-idx1-ubyte");
    if !images_path.exists() || !labels_path.exists() {
        panic!("no host-local MNIST idx dataset under ${DATASET_DIR_ENV} (unset or missing)");
    }
    images_path
}
fn lower_real_mnist() -> Lowered {
    let model_path = env::var(MODEL_PATH_ENV).expect("PROXIMA_MNIST_ONNX names mnist.onnx");
    let bytes = fs::read(&model_path).expect("read the real mnist.onnx checkpoint");
    let model = parse_complete(&bytes).expect("parse real mnist.onnx");
    let graph = model.graph.as_ref().expect("real mnist model has a graph");
    lower_graph(graph).expect("lower the real mnist.onnx graph to Op")
}
fn load_real_mnist_program() -> (Lowered, String, NodeId, PathBuf) {
    let images_path = require_mnist_fixtures();
    let lowered = lower_real_mnist();
    let inputs = &lowered.graph_inputs;
    let input_name = inputs.first().expect("mnist model has an input").clone();
    let outputs = &lowered.graph_outputs;
    let output_node = outputs.first().expect("mnist model has an output").1;
    (lowered, input_name, output_node, images_path)
}
fn idx_header(bytes: &[u8]) -> (usize, Vec<usize>) {
    let dimension_count = bytes[3] as usize;
    let item_count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let extents = bytes[8..4 + dimension_count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_be_bytes(*chunk) as usize)
        .collect();
    (item_count, extents)
}
fn load_normalized_images(path: &Path, limit: usize) -> Vec<Vec<f32>> {
    let bytes = fs::read(path).expect("read idx3 image file");
    let (item_count, extents) = idx_header(&bytes);
    let pixel_count = extents.iter().product::<usize>();
    let take = item_count.min(limit);
    let header_length = 4 + extents.len() * 4 + 4;
    (0..take)
        .map(|image_index| {
            let start = header_length + image_index * pixel_count;
            bytes[start..start + pixel_count]
                .iter()
                .map(|&pixel| ((pixel as f32 / 255.0) - 0.1307) / 0.3081)
                .collect()
        })
        .collect()
}

fn evaluate_mnist(
    lowered: &Lowered,
    input_name: &str,
    output_node: NodeId,
    initializers: &[(&str, &[f32])],
    image: &[f32],
) {
    let mut named = initializers.to_vec();
    named.push((input_name, image));
    let _ = evaluate_named(&lowered.program, &[], &named, &[output_node])
        .expect("evaluate real mnist image");
}
fn run_mnist_loop(
    lowered: &Lowered,
    input_name: &str,
    output_node: NodeId,
    initializers: &[(&str, &[f32])],
    images_path: &Path,
) -> (usize, usize) {
    let images = load_normalized_images(images_path, IMAGE_COUNT);
    assert!(images.len() >= IMAGE_COUNT, "got {} images", images.len());
    evaluate_mnist(lowered, input_name, output_node, initializers, &images[0]);
    epilogue_fuse_reset();
    let count_before = ALLOCATIONS.with(Cell::get);
    for image in images.iter() {
        evaluate_mnist(lowered, input_name, output_node, initializers, image);
    }
    (ALLOCATIONS.with(Cell::get) - count_before, images.len())
}

fn report_runtime_fusion_totals(image_count: usize) {
    let (hits, elements, nanos) = epilogue_fuse_totals();
    let image_count = image_count as f64;
    eprintln!(
        "epilogue_fuse_alloc: hits={hits} elements={elements} nanos={nanos} hits_per_image={:.4} elements_per_image={:.4}",
        hits as f64 / image_count,
        elements as f64 / image_count
    );
}

fn bind_mnist_ops(lowered: &Lowered, output_node: NodeId) -> Vec<BoundOp> {
    let options = StepOptions {
        fuse_cached_attention: true,
        allow_fusion: true,
        numeric_policy: NumericPolicy::bit_exact(),
    };
    let (bound, _) = bind_step_ops(
        &lowered.program,
        &[],
        &[output_node],
        options,
        &LeafFormats::none(),
        None,
    )
    .expect("the binder evaluate_named uses accepts the real mnist graph");
    bound
}

fn bound_epilogued_reduce_count(lowered: &Lowered, output_node: NodeId) -> usize {
    bind_mnist_ops(lowered, output_node)
        .iter()
        .filter(|bound_op| {
            matches!(
                &bound_op.kind,
                BoundOpKind::Reduce {
                    epilogue_operands,
                    ..
                } if !epilogue_operands.is_empty()
            )
        })
        .count()
}

#[test]
fn fused_eval_loop_allocation_count_over_100_plus_images() {
    let (lowered, input, node, path) = load_real_mnist_program();
    let weights: Vec<_> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let (total_allocations, image_count) = run_mnist_loop(&lowered, &input, node, &weights, &path);
    let per_image = total_allocations as f64 / image_count as f64;
    eprintln!(
        "epilogue_fuse_alloc: images={image_count} total_allocations={total_allocations} per_image={per_image:.4}"
    );
    report_runtime_fusion_totals(image_count);
    let bound_epilogues = bound_epilogued_reduce_count(&lowered, node);
    eprintln!("epilogue_fuse_alloc: bound_epilogued_reduces={bound_epilogues}");
    assert!(
        bound_epilogues > 0,
        "epilogue fusion must fire on the real mnist model (N==0 tripwire)"
    );
}
