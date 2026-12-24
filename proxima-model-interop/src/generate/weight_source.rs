//! Where a [`super::LoadedModel`]'s weights and vocabulary come from: the
//! GGUF the metadata was read from, or a Hugging Face directory whose
//! tensors bind under the family's binding profile while the same GGUF
//! header supplies the descriptor and hyperparameters.
//!
//! Teaching pointer: [`super::LoadedModel::load`] is the `Gguf` arm and
//! [`super::LoadedModel::load_from_hf_directory`] the `Directory` arm; both
//! run the one `load_inner` pipeline and differ only at the calls below.

use proxima_gguf::pipe::ParsedGguf;
use proxima_tensor::spec::ModelDescriptor;

use crate::error::InteropError;
use crate::hf_bind::HfShard;
use crate::lowering::{
    BoundProgram, KvLayout, bind_checkpoint_with_kv_layout_and_precision, bind_hf_configured,
    bind_prefill_row_cut_with_precision, bind_speculative_verify_with_precision,
};
use crate::serving::WeightPrecisionRule;

pub(super) enum WeightSource<'shards, 'file> {
    Gguf,
    Directory {
        header_bytes: &'file [u8],
        shards: &'shards [HfShard<'file>],
    },
}

impl<'file> WeightSource<'_, 'file> {
    pub(super) fn bind(
        &self,
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        kv_layout: KvLayout,
        descriptor: Option<&ModelDescriptor>,
        weight_precision: &[WeightPrecisionRule<'_>],
    ) -> Result<BoundProgram<'file>, InteropError> {
        match self {
            Self::Gguf => {
                let bound = bind_checkpoint_with_kv_layout_and_precision(
                    parsed,
                    file_bytes,
                    kv_layout,
                    weight_precision,
                )?;
                match descriptor {
                    Some(config) => bound.lowered_from(config, parsed, file_bytes),
                    None => Ok(bound),
                }
            }
            Self::Directory {
                header_bytes,
                shards,
                ..
            } => bind_hf_configured(parsed, header_bytes, kv_layout, shards, descriptor, weight_precision),
        }
    }

    pub(super) fn speculative_verify(
        &self,
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        kv_layout: KvLayout,
        descriptor: Option<&ModelDescriptor>,
        weight_precision: &[WeightPrecisionRule<'_>],
    ) -> Result<Option<BoundProgram<'file>>, InteropError> {
        match self {
            Self::Gguf => bind_speculative_verify_with_precision(
                parsed,
                file_bytes,
                kv_layout,
                descriptor,
                weight_precision,
            ),
            Self::Directory { .. } => Ok(None),
        }
    }

    pub(super) fn prefill_row_cut(
        &self,
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        kv_layout: KvLayout,
        descriptor: Option<&ModelDescriptor>,
        weight_precision: &[WeightPrecisionRule<'_>],
    ) -> Result<Option<BoundProgram<'file>>, InteropError> {
        match self {
            Self::Gguf => bind_prefill_row_cut_with_precision(
                parsed,
                file_bytes,
                kv_layout,
                descriptor,
                weight_precision,
            ),
            Self::Directory { .. } => Ok(None),
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn mapped_bytes(&self, file_bytes: &[u8]) -> u64 {
        match self {
            Self::Gguf => file_bytes.len() as u64,
            Self::Directory { shards, .. } => shards.iter().map(|shard| shard.1.len() as u64).sum(),
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn weight_class_bytes(
        &self,
        parsed: &ParsedGguf,
        file_bytes: &[u8],
    ) -> (u64, u64, u64) {
        match self {
            Self::Gguf => crate::bind::tensor_bytes_by_class(parsed),
            Self::Directory { .. } => (self.mapped_bytes(file_bytes), 0, 0),
        }
    }

    pub(super) fn checkpoint_bytes(&self, file_bytes: &[u8]) -> usize {
        match self {
            Self::Gguf => file_bytes.len(),
            Self::Directory { shards, .. } => shards.iter().map(|shard| shard.1.len()).sum(),
        }
    }
}

#[cfg(test)]
#[test]
#[allow(clippy::expect_used)]
fn directory_and_gguf_share_configured_recurrent_verification() {
    use super::{LoadedModel, ServingConfig, recurrent_checkpoint_fixture::recurrent_checkpoint};
    use proxima_safetensors::{HEADER_LEN_BYTES, SafetensorsModel, TensorPayload};
    let source = recurrent_checkpoint(false);
    let header = proxima_gguf::parse_complete(&source).expect("fixture");
    let files = header.tensors.chunks(header.tensors.len().div_ceil(2)).map(|chunk| {
        let tensors = chunk.iter().map(|tensor| {
            let start = (header.data_offset + tensor.offset) as usize;
            let len = tensor.nbytes().expect("tensor bytes") as usize;
            assert_eq!(len, tensor.element_count() as usize * size_of::<f32>());
            TensorPayload {
                name: tensor.name.clone(),
                dtype: proxima_numeric::DType::FLOAT32,
                shape: tensor.dims.iter().rev().copied().collect(),
                data: &source[start..start + len],
            }
        }).collect();
        proxima_safetensors::write_complete(&SafetensorsModel {
            tensors, metadata: Default::default(),
        }).expect("write shard")
    }).collect::<Vec<_>>();
    let shards = files.iter().map(|file| {
        let manifest = proxima_safetensors::parse_complete(file).expect("shard");
        let start = HEADER_LEN_BYTES as u64
            + u64::from_le_bytes(file[..HEADER_LEN_BYTES].try_into().expect("header length"));
        (manifest, file.as_slice(), start)
    }).collect::<Vec<_>>();
    let config = ServingConfig {
        speculative_verify_override: Some(true),
        temperature: 0.0,
        ..Default::default()
    };
    let vocab = proxima_tokenizer::gguf::vocab_from_metadata(&header).expect("vocab");
    let model = LoadedModel::load_from_hf_directory_with_serving(
        &header, &[], &shards, vocab, &config,
    ).expect("directory with no GGUF payload");
    assert!(model.recurrent_speculative_verify.is_some());
    let reference = LoadedModel::load_with_serving(&header, &source, &config).expect("gguf");
    let mut stats = crate::SpeculativeDecodeStats::default();
    let (ids, ..) = model.generate_streaming_with_speculative_stats(
        "test", 5, config, &mut |_| core::ops::ControlFlow::Continue(()),
        &mut stats, Some(2),
    ).expect("verify two draft rows");
    assert!(stats.verify_steps > 0);
    assert!(!ids.is_empty());
    let expected = reference.generate_with_serving_config("test", 5, config).expect("greedy").0;
    assert_eq!(ids, expected);
}
