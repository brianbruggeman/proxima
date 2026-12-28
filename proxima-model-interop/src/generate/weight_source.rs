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
};
use crate::serving::WeightPrecisionRule;

/// Projection order belongs to the physical weight source. Absent settings
/// inherit the header descriptor and are independent of the execution target.
#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DirectoryLayout {
    /// Floating leaves to materialize in graph order, using the standard binding rules.
    #[serde(alias = "decode_f32")]
    pub decode_host: Vec<alloc::string::String>,
    pub v_head_reordered: Option<bool>,
    pub ssm_out_head_major: Option<bool>,
    pub fused_recurrent_projections: Option<bool>,
    pub aliases: Vec<crate::profiles::TensorAlias>,
}

impl From<Vec<crate::profiles::TensorAlias>> for DirectoryLayout {
    fn from(aliases: Vec<crate::profiles::TensorAlias>) -> Self {
        Self { aliases, ..Self::default() }
    }
}

// One source per load. Keep the borrowed directory table inline.
#[allow(clippy::large_enum_variant)]
pub(super) enum WeightSource<'shards, 'file> {
    Gguf,
    Directory {
        header_bytes: &'file [u8],
        shards: &'shards [HfShard<'file>],
        mappings: &'shards [crate::CheckpointMapping],
        binding: Option<&'shards crate::profiles::BindingProfile>,
        table: Option<(&'file str, crate::AffineRows<'file>)>,
        host_bytes: usize,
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
                mappings,
                table,
                binding,
                ..
            } => bind_hf_configured(
                parsed, header_bytes, kv_layout, shards, descriptor, weight_precision,
                (*binding, table.as_ref(), mappings),
            ),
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
            Self::Directory { shards, host_bytes, .. } => host_bytes + shards.iter().map(|shard| shard.1.len()).sum::<usize>(),
        }
    }
}

#[cfg(test)]
#[test]
#[allow(clippy::expect_used)]
fn directory_and_gguf_share_configured_recurrent_verification() {
    exercise_directory(false, false);
}

#[cfg(test)]
#[test]
fn streamed_directory_rows_match_greedy_during_recurrent_verification() {
    exercise_directory(true, false);
}

#[cfg(test)]
#[test]
fn folded_directory_matches_unfolded_recurrent_verification() {
    exercise_directory(false, true);
}

#[cfg(test)]
#[allow(clippy::expect_used)]
fn exercise_directory(stream: bool, folded: bool) {
    use super::{LoadedModel, ServingConfig, recurrent_checkpoint_fixture::recurrent_checkpoint};
    use proxima_safetensors::{HEADER_LEN_BYTES, SafetensorsModel, TensorPayload};
    use proxima_numeric::{NumericFormat, decode::HostElement};
    use crate::hf_bind::affine_gate::tests::{scale_dtype, unsigned_dtype, UNIT_SCALE};
    let scale_dtype = scale_dtype(UNIT_SCALE);
    let code_dtype = unsigned_dtype(u32::BITS);
    const LEAF: &str = "token_embd.weight";
    const OUTPUT: &str = "output.weight";
    const SOURCE: &str = "model.lm_head.weight";
    let mut source = recurrent_checkpoint(folded);
    let header = proxima_gguf::parse_complete(&source).expect("fixture");
    let embedding = header.tensors.iter().find(|t| t.name == LEAF).expect("embedding");
    let height = embedding.dims[1] as usize;
    assert_eq!(embedding.dims[0], 64);
    let mut biases = Vec::new();
    if stream {
        let start = (header.data_offset + embedding.offset) as usize;
        let data = &mut source[start..start + embedding.nbytes().expect("size") as usize];
        for (i, group) in data.chunks_exact_mut(32 * size_of::<HostElement>()).enumerate() {
            let (value, half) = [(HostElement::from(1u8), 0x3c00u16), (2., 0x4000), (3., 0x4200), (4., 0x4400)][i % 4];
            biases.extend(half.to_le_bytes());
            for cell in group.chunks_exact_mut(size_of::<HostElement>()) {
                cell.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    let mut stacks = Vec::new();
    if folded {
        // A constant folded row of 1/32 contracted against H16 D x is
        // -x[0]/8 per block when D is all negative. Store those exact
        // coefficients in the unrotated reference, independent of lowering.
        const BLOCK: usize = 16;
        for t in header.tensors.iter().filter(|t| t.name.ends_with("_exps.weight")) {
            let [width, rows, experts] = t.dims.as_slice() else { panic!("stack") };
            let start = (header.data_offset + t.offset) as usize;
            let data = &mut source[start..start + t.nbytes().unwrap() as usize];
            data.fill(0);
            for block in data.chunks_exact_mut(BLOCK * size_of::<HostElement>()) {
                block[..4].copy_from_slice(&(-0.125 as HostElement).to_le_bytes());
            }
            let module = t.name.strip_suffix(".weight").unwrap();
            let count = (*experts * *rows * *width / 32) as usize;
            let codes = vec![0u8; count * 24];
            let scales = 0x3c00u16.to_le_bytes().repeat(count);
            let biases = 0x2800u16.to_le_bytes().repeat(count);
            let signs = 0xbc00u16.to_le_bytes().repeat(*width as usize);
            let groups = vec![*experts, *rows, *width / 32];
            let plane = |suffix, dtype, shape, data| TensorPayload {
                name: format!("{module}.{suffix}"), dtype, shape, data,
            };
            stacks.push(proxima_safetensors::write_complete(&SafetensorsModel {
                tensors: vec![
                    plane("weight", code_dtype, vec![*experts, *rows, *width * 6 / 32], &codes),
                    plane("oqh_scales", scale_dtype, groups.clone(), &scales),
                    plane("oqh_biases", scale_dtype, groups, &biases),
                    plane("oqh_signs", scale_dtype, vec![*width / BLOCK as u64, BLOCK as u64], &signs),
                ], metadata: Default::default(),
            }).unwrap());
        }
        assert!(!stacks.is_empty());
    }
    let mut files = header.tensors.chunks(header.tensors.len().div_ceil(2)).map(|chunk| {
        let tensors = chunk.iter().filter(|t| (!stream || t.name != LEAF)
            && (!folded || !t.name.ends_with("_exps.weight"))).map(|tensor| {
            let start = (header.data_offset + tensor.offset) as usize;
            let len = tensor.nbytes().expect("tensor bytes") as usize;
            assert_eq!(len, tensor.element_count() as usize * size_of::<HostElement>());
            TensorPayload {
                name: if stream && tensor.name == OUTPUT { SOURCE.into() } else { tensor.name.clone() },
                dtype: NumericFormat::host_element().to_dtype().unwrap(),
                shape: tensor.dims.iter().rev().copied().collect(),
                data: &source[start..start + len],
            }
        }).collect();
        proxima_safetensors::write_complete(&SafetensorsModel {
            tensors, metadata: Default::default(),
        }).expect("write shard")
    }).collect::<Vec<_>>();
    if stream {
        let codes = vec![0u8; height * 48];
        let scales = 0x3c00u16.to_le_bytes().repeat(height * 2);
        let plane = |suffix, dtype, width, data| TensorPayload {
            name: format!("embedding.shards.0.{suffix}"), dtype,
            shape: vec![height as u64, width], data,
        };
        files.push(proxima_safetensors::write_complete(&SafetensorsModel {
            tensors: vec![
                plane("weight", code_dtype, 12, &codes),
                plane("scales", scale_dtype, 2, &scales),
                plane("biases", scale_dtype, 2, &biases),
            ], metadata: Default::default(),
        }).expect("write table"));
    }
    files.append(&mut stacks);
    let mut shards = files.iter().map(|file| {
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
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if !stream && !folded {
        let limited = ServingConfig {
            gpu_memory_limit_bytes: Some(0),
            gpu_layers: crate::GPU_LAYERS_ALL,
            ..config
        };
        let vocab = proxima_tokenizer::gguf::vocab_from_metadata(&header).expect("vocab");
        for result in [
            LoadedModel::load_with_serving(&header, &source, &limited),
            LoadedModel::load_from_hf_directory_with_serving(&header, &[], &shards, vocab, &limited),
        ] {
            assert!(matches!(result, Err(crate::InteropError::MemoryBudgetExceeded {
                limit_bytes: 0, kv_cache_bytes: 0, arena_allowance_bytes: 0, ..
            })));
        }
    }
    let vocab = proxima_tokenizer::gguf::vocab_from_metadata(&header).expect("vocab");
    let model = if stream {
        let table = proxima_primitives::driver::block_on(crate::AffineRows::bind(
            &shards, b"embedding", height as u32, 64,
        )).expect("bind embedding");
        let aliases = vec![crate::profiles::TensorAlias::Rename {
            leaf: OUTPUT.into(), from: SOURCE.into(),
        }];
        LoadedModel::load_from_hf_directory_with_binding(
            &header, &[], &mut shards, vocab, &config, aliases, Some((LEAF, table)),
        )
    } else {
        LoadedModel::load_from_hf_directory_with_serving(&header, &[], &shards, vocab, &config)
    }.expect("directory with no GGUF payload");
    assert_eq!(model.affine_rows.is_some(), stream);
    assert!(model.recurrent_speculative_verify.is_some());
    let mut stats = crate::SpeculativeDecodeStats::default();
    let (ids, ..) = model.generate_streaming_with_speculative_stats(
        "test", 5, config, &mut |_| core::ops::ControlFlow::Continue(()),
        &mut stats, Some(2),
    ).expect("verify two draft rows");
    assert!(stats.verify_steps > 0);
    assert!(!ids.is_empty());
    // Both checkpoints use the same tensor names with different backing.
    // Release the directory residency before binding the GGUF reference.
    drop(model);
    let reference = LoadedModel::load_with_serving(&header, &source, &config).expect("gguf");
    let expected = reference.generate_with_serving_config("test", 5, config).expect("greedy").0;
    assert_eq!(ids, expected);
}
