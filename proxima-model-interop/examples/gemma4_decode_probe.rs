use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use proxima_model_interop::InteropError;

fn main() -> Result<(), InteropError> {
    let argument = std::env::args()
        .nth(1)
        .unwrap_or_else(|| panic!("gemma4_decode_probe: the gemma4 gguf path is required; pass it as the first argument"));
    let candidate = Path::new(&argument);
    let mut file = File::open(candidate)?;
    let mut header_buf = Vec::new();
    let mut grown = None;
    for cap in [4usize << 20, 16 << 20, 64 << 20, 256 << 20] {
        header_buf.resize(cap, 0);
        file.seek(SeekFrom::Start(0))?;
        let read = file.read(&mut header_buf)?;
        header_buf.truncate(read);
        if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header_buf) {
            grown = Some(parsed);
            break;
        }
    }
    let Some(parsed) = grown else {
        return Err(InteropError::SidecarIo(std::io::Error::other(
            "gguf metadata region did not fit",
        )));
    };

    let vocab = proxima_tokenizer::gguf::vocab_from_metadata(&parsed)?;

    let text = "The capital of France is Paris";
    let ids = proxima_tokenizer::encode(text, &vocab)?;
    let decoded = proxima_tokenizer::decode(&ids, &vocab)?;
    println!("ids = {ids:?}");
    println!("decoded = {decoded:?}");
    println!(
        "contains literal U+2581 (▁): {}",
        decoded.contains('\u{2581}')
    );
    println!(
        "is_unigram (gate that skips unescape): {}",
        vocab.is_unigram()
    );
    Ok(())
}
