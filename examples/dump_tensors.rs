use memmap2::MmapOptions;
use proxima_gguf::parse_complete;
use std::fs::File;
use std::io;

fn main() -> io::Result<()> {
    let model_path = std::env::args()
        .nth(1)
        .ok_or_else(|| io::Error::other("argument 1 is required: dump_tensors <model.gguf>"))?;
    let file = File::open(&model_path)?;
    // SAFETY: the opened model remains read-only while this mapping is used.
    let mmap = unsafe { MmapOptions::new().map(&file) }?;
    let parsed = parse_complete(&mmap)
        .map_err(|error| io::Error::other(format!("parse {model_path}: {error}")))?;

    for tensor in &parsed.tensors {
        let dims_str = tensor
            .dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let codec = format!("{:?}", tensor.ggml_type);
        let element_count = tensor.element_count();
        println!(
            "{}\t[{}]\t{}\t{}",
            tensor.name, dims_str, codec, element_count
        );
    }
    Ok(())
}
