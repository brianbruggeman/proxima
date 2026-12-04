//! The shared path is generic: a convolutional classifier of another family than the embedding model the
//! parity cells use runs through the same `parse_complete`, `lower_graph_pinned_decoded`, `plan_named` and
//! `execute_plan_named` calls on CPU and Metal. Top-1 is scored over the first 1000 images of the MNIST
//! `t10k` split.

#![cfg(feature = "onnx-door")]

use std::env;
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, ensure};

#[path = "support/shared_path.rs"]
mod shared_path;

use shared_path::{SharedBatch, SharedPath};

const MODEL_PATH_ENV: &str = "PROXIMA_MNIST_ONNX";
const DATASET_RELATIVE_DIRECTORY: &str = ".cache/burn-dataset/mnist/test";
const IMAGES_FILE: &str = "t10k-images-idx3-ubyte";
const LABELS_FILE: &str = "t10k-labels-idx1-ubyte";
const INPUT_NAME: &str = "input.1";
const IMAGE_COUNT: usize = 1000;
const CLASS_COUNT: u64 = 10;
const MIN_ACCURACY: f64 = 0.98;
const PIXEL_MEAN: f32 = 0.1307;
const PIXEL_DEVIATION: f32 = 0.3081;

#[derive(Clone, Copy)]
enum Target {
    Cpu,
    #[cfg(feature = "metal")]
    Metal,
}

impl Target {
    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "metal")]
            Self::Metal => "metal",
        }
    }

    fn path_target(self) -> shared_path::Target {
        match self {
            Self::Cpu => shared_path::Target::CPU,
            #[cfg(feature = "metal")]
            Self::Metal => shared_path::Target::METAL,
        }
    }
}

fn model_path() -> PathBuf {
    env::var_os(MODEL_PATH_ENV).map(PathBuf::from).unwrap_or_default()
}

fn read_dataset_file(name: &str) -> Result<Vec<u8>> {
    let path = PathBuf::from(env::var_os("HOME").context("HOME is not set")?)
        .join(DATASET_RELATIVE_DIRECTORY)
        .join(name);
    fs::read(&path).with_context(|| format!("read mnist dataset file {}", path.display()))
}

fn be_u32(bytes: &[u8], offset: usize) -> Result<usize> {
    let word: [u8; 4] = bytes
        .get(offset..offset + 4)
        .context("idx header is truncated")?
        .try_into()?;
    Ok(usize::try_from(u32::from_be_bytes(word))?)
}

fn idx_layout(bytes: &[u8]) -> Result<(usize, usize, usize)> {
    let dimensions = usize::from(*bytes.get(3).context("idx header is truncated")?);
    let count = be_u32(bytes, 4)?;
    let item_size = (2..=dimensions)
        .map(|axis| be_u32(bytes, axis * 4))
        .product::<Result<usize>>()?;
    ensure!(item_size > 0, "idx items have no extent");
    Ok((count, item_size, 4 + dimensions * 4))
}

fn idx_items(bytes: &[u8], limit: usize) -> Result<Vec<&[u8]>> {
    let (count, item_size, offset) = idx_layout(bytes)?;
    ensure!(
        count >= limit,
        "idx file holds {count} items, expected at least {limit}"
    );
    let payload = bytes.get(offset..).context("idx payload is missing")?;
    ensure!(
        payload.len() >= limit * item_size,
        "idx payload is {} bytes, expected at least {}",
        payload.len(),
        limit * item_size
    );
    Ok(payload.chunks_exact(item_size).take(limit).collect())
}

fn normalized_images(count: usize) -> Result<Vec<Vec<f32>>> {
    let bytes = read_dataset_file(IMAGES_FILE)?;
    Ok(idx_items(&bytes, count)?
        .into_iter()
        .map(|pixels| {
            pixels
                .iter()
                .map(|pixel| (f32::from(*pixel) / 255.0 - PIXEL_MEAN) / PIXEL_DEVIATION)
                .collect()
        })
        .collect())
}

fn labels(count: usize) -> Result<Vec<usize>> {
    let bytes = read_dataset_file(LABELS_FILE)?;
    Ok(idx_items(&bytes, count)?
        .into_iter()
        .map(|item| usize::from(item[0]))
        .collect())
}

fn top1_accuracy(predicted: &[usize], expected: &[usize]) -> f64 {
    let correct = predicted
        .iter()
        .zip(expected)
        .filter(|(left, right)| left == right)
        .count();
    correct as f64 / expected.len() as f64
}

fn argmax(scores: &[f32]) -> Result<usize> {
    scores
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .context("the shared path returned no class scores")
}

fn build_path(target: Target) -> Result<SharedPath> {
    let path = model_path();
    let bytes = fs::read(&path).with_context(|| format!("read model {} (set {MODEL_PATH_ENV})", path.display()))?;
    Ok(SharedPath::from_bytes(bytes, target.path_target()))
}

async fn classify(path: &SharedPath, image: &[f32]) -> Result<usize> {
    let batch = SharedBatch {
        pins: Default::default(),
        inputs: vec![(INPUT_NAME.to_owned(), image.to_vec())],
    };
    let output = path
        .call(batch)
        .await
        .map_err(|error| anyhow!("shared path call: {error}"))?;
    let (name, node) = output.outputs.first().context("the model has no output")?;
    let (scores, shape) = output
        .evaluated
        .get(*node)
        .context("shared path output is missing")?;
    ensure!(
        shape == [1, CLASS_COUNT],
        "output {name} has shape {shape:?}"
    );
    argmax(scores)
}

async fn predictions(target: Target, images: &[Vec<f32>]) -> Result<Vec<usize>> {
    let path = build_path(target)?;
    let mut predicted = Vec::with_capacity(images.len());
    for image in images {
        predicted.push(classify(&path, image).await?);
    }
    Ok(predicted)
}

async fn top1_through_the_shared_path(target: Target) -> Result<()> {
    let images = normalized_images(IMAGE_COUNT)?;
    let expected = labels(IMAGE_COUNT)?;

    let predicted = predictions(target, &images).await?;

    let accuracy = top1_accuracy(&predicted, &expected);
    println!(
        "onnx_generic target={} images={} accuracy={accuracy:.4}",
        target.label(),
        predicted.len()
    );
    ensure!(
        predicted.len() == IMAGE_COUNT,
        "{} images classified",
        predicted.len()
    );
    ensure!(
        accuracy >= MIN_ACCURACY,
        "{} top-1 {accuracy:.4} is below {MIN_ACCURACY}",
        target.label()
    );
    Ok(())
}

#[proxima::test]
async fn onnx_generic_mnist_cpu_top1_at_least_0_98_over_first_1000_t10k_images() -> Result<()>
{
    top1_through_the_shared_path(Target::Cpu).await
}

#[cfg(feature = "metal")]
fn metal_bound_bytes() -> u64 {
    omega::metal::BLOCK_NOCOPY_BOUND_BYTES.get() + omega::metal::BLOCK_COPIED_BYTES.get()
}

#[cfg(feature = "metal")]
#[proxima::test]
async fn onnx_generic_mnist_metal_top1_at_least_0_98() -> Result<()> {
    let bound_before = metal_bound_bytes();

    top1_through_the_shared_path(Target::Metal).await?;

    let bound = metal_bound_bytes() - bound_before;
    println!("onnx_generic target=metal bound_bytes={bound}");
    ensure!(bound > 0, "the metal shared path bound no bytes to metal buffers");
    Ok(())
}

#[test]
fn onnx_generic_labels_compared_with_themselves_score_1_0() -> Result<()> {
    let expected = labels(IMAGE_COUNT)?;

    let accuracy = top1_accuracy(&expected, &expected);

    ensure!(expected.len() == IMAGE_COUNT, "{} labels", expected.len());
    ensure!(
        (accuracy - 1.0).abs() < f64::EPSILON,
        "identity accuracy is {accuracy}"
    );
    Ok(())
}

#[test]
fn onnx_generic_labels_shuffled_by_one_position_score_below_0_98() -> Result<()> {
    let expected = labels(IMAGE_COUNT)?;
    let mut shifted = expected.clone();
    shifted.rotate_left(1);

    let accuracy = top1_accuracy(&shifted, &expected);

    println!("onnx_generic shifted_labels accuracy={accuracy:.4}");
    ensure!(
        accuracy < MIN_ACCURACY,
        "labels shifted by one position still score {accuracy}"
    );
    Ok(())
}
