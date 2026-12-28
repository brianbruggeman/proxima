//! Mapped backing for the same directory binder used by in-memory callers.
use super::{CheckpointMapping, CheckpointSourceError};
use crate::{AffineRows, DirectoryLayout, HfShard, InteropError, LoadedModel, ServingConfig};
use proxima_gguf::pipe::ParsedGguf;
use std::{io, path::Path};

/// An optional logical matrix backed by numbered affine shards.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectoryTable {
    /// Matrix in the graph descriptor.
    pub leaf: String,
    /// Checkpoint module containing the numbered parts.
    pub source: String,
}

/// Owns the mappings borrowed by a loaded model. Only descriptors and
/// mapping handles are retained here, independent of the selected device.
pub struct MappedDirectory {
    files: Vec<CheckpointMapping>,
    table: Option<DirectoryTable>,
}

// SAFETY: The private files vector is built only by open() below, exclusively
// from CheckpointMapping::open_file (File + immutable Mmap, both Send + Sync).
// No API accepts a caller-supplied mapping or exposes mutable access. In
// particular a Linux Pmem mapping can never enter this collection.
#[cfg(target_os = "linux")]
unsafe impl Send for MappedDirectory {}
// SAFETY: The same file-only invariant holds for shared access. Loading
// borrows read-only slices and builds its own descriptors per call.
#[cfg(target_os = "linux")]
unsafe impl Sync for MappedDirectory {}

fn invalid(reason: &'static str) -> InteropError {
    InteropError::InvalidRecurrentConfig { reason }
}

impl MappedDirectory {
    /// Map a local directory without joining the shard payloads.
    ///
    /// # Errors
    /// Returns an error on unreadable files or an empty weight source.
    pub fn open(
        directory: &Path,
        table: Option<DirectoryTable>,
    ) -> Result<Self, CheckpointSourceError> {
        let mut files = Vec::new();
        for entry in directory.read_dir()? {
            let path = entry?.path();
            if path
                .extension()
                .is_some_and(|suffix| suffix == "safetensors")
            {
                files.push(CheckpointMapping::open_file(&path)?);
            }
        }
        if files.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no SafeTensors shards").into());
        }
        Ok(Self { files, table })
    }

    /// File-backed bytes, including any host-only tables.
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|file| file.bytes().len() as u64)
            .sum()
    }

    fn shards(&self) -> Result<Vec<HfShard<'_>>, InteropError> {
        let mut shards = Vec::with_capacity(self.files.len());
        for file in &self.files {
            let bytes = file.bytes();
            let manifest = proxima_safetensors::parse_complete(bytes)?;
            const PREFIX: usize = proxima_safetensors::HEADER_LEN_BYTES;
            let (length, _) = bytes
                .split_first_chunk::<PREFIX>()
                .ok_or_else(|| invalid("missing shard header length"))?;
            let start = u64::from_le_bytes(*length)
                .checked_add(PREFIX as u64)
                .ok_or_else(|| invalid("invalid shard header length"))?;
            shards.push((manifest, bytes, start));
        }
        Ok(shards)
    }

    /// Bind the directory using the descriptor and tokenizer from the supplied
    /// header. All target selection and lowering stays in the standard loader.
    ///
    /// # Errors
    /// Reject malformed shards, missing matrices and incompatible layouts.
    pub fn load<'file>(
        &'file self,
        header: &ParsedGguf,
        header_bytes: &'file [u8],
        config: &ServingConfig<'_>,
        layout: DirectoryLayout,
    ) -> Result<LoadedModel<'file>, InteropError> {
        let mut shards = self.shards()?;
        let vocab = proxima_tokenizer::gguf::vocab_from_metadata(header)?;
        let table = if let Some(binding) = &self.table {
            let tensor = header
                .tensors
                .iter()
                .find(|t| t.name.as_bytes() == binding.leaf.as_bytes())
                .ok_or_else(|| invalid("missing directory table leaf"))?;
            let [width, height] = tensor.dims.as_slice() else {
                return Err(invalid("directory table must be a matrix"));
            };
            let rows = proxima_primitives::driver::block_on(AffineRows::bind(
                &shards,
                binding.source.as_bytes(),
                (*height)
                    .try_into()
                    .map_err(|_| invalid("directory table height overflow"))?,
                (*width)
                    .try_into()
                    .map_err(|_| invalid("directory table width overflow"))?,
            ))?;
            #[cfg(all(feature = "gpu", unix))]
            let rows = {
                let mut rows = rows;
                if config.prefill.row_workers != 0 {
                    rows.attach_pages(&self.files);
                }
                rows
            };
            Some((binding.leaf.as_str(), rows))
        } else {
            None
        };
        LoadedModel::load_from_hf_directory_with_mappings(
            header,
            header_bytes,
            (&mut shards, &self.files),
            vocab,
            config,
            layout,
            table,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::MappedDirectory;
    use std::fs;

    #[test]
    fn directory_can_be_shared_by_inference_workers() {
        fn assert_shareable<T: Send + Sync>() {}
        assert_shareable::<MappedDirectory>();
    }

    #[test]
    fn directory_requires_shards_and_checks_their_headers() -> std::io::Result<()> {
        let root = tempfile::tempdir()?;
        fs::write(root.path().join("config.json"), b"{}")?;
        assert!(MappedDirectory::open(root.path(), None).is_err());
        fs::write(root.path().join("weights.safetensors"), b"short")?;
        let directory = MappedDirectory::open(root.path(), None).expect("map local file");
        assert_eq!(directory.mapped_bytes(), 5);
        assert!(directory.shards().is_err());
        Ok(())
    }
}
