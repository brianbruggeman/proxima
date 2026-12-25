//! Binding a program out of a sharded Hugging Face directory: each shard is
//! bound by [`super::bind_safetensors_program_leaves`] for the leaves it
//! stores, and the per-shard [`BoundWeights`] are concatenated.
//!
//! A fused expert tensor that the single-file binder borrows as one range per
//! expert is copied here into one contiguous stack, because the Metal decode
//! path reads a named contiguous stack (the per-expert ranges substitute only
//! on the CPU path); that copy is the cost this loader pays that
//! [`super::bind_safetensors_program_leaves`] does not.
//!
//! Teaching pointer: a single-file checkpoint is the one-element case, so a
//! caller holds one code path for both layouts. An input the program declares
//! that no shard stores and whose name does not end in `.weight` is a runtime
//! input the decode loop supplies (`ids`, `rope_cos`, `kv_cache.*`); a
//! `.weight` leaf no shard stores is a missing tensor and is reported.

use alloc::string::String;
use proxima_primitives::pipe::Pipe;

use proxima_safetensors::Manifest;
use proxima_tensor::op::Op;

use super::bind_sources;
use crate::bind::BoundWeights;
use crate::error::InteropError;
use crate::profiles::{BindingProfile, TensorAlias};

const WEIGHT_SUFFIX: &[u8] = b".weight";

/// One safetensors file of a directory: its parsed header, the whole file's
/// bytes and the offset where tensor data begins (`8 + header length`).
pub type HfShard<'file> = (Manifest, &'file [u8], u64);

pub(crate) fn stores(manifest: &Manifest, binding: &BindingProfile, name: &str) -> bool {
    manifest.tensor(name).is_some()
        || binding
            .aliases_for(name)
            .any(|(alias, prefix)| match alias {
                TensorAlias::Rename { from, .. } | TensorAlias::Part { from, .. } | TensorAlias::Parts { from, .. }
                | TensorAlias::UnitOffset { from, .. } | TensorAlias::NegativeExp { from, .. } => {
                    super::alias_entry(manifest, prefix.as_bytes(), from.as_bytes()).is_some()
                }
                TensorAlias::Join { .. } | TensorAlias::Columns { .. } => false,
            })
}

/// The reader records the source geometry without reading tensor payloads.
struct ReadDirectory<'a, 'file>(&'a [HfShard<'file>]);

struct SourceConfig<'a, 'file> {
    shards: &'a [HfShard<'file>],
    mapped_bytes: Option<usize>,
    tensors: usize,
}

impl<'a, 'file> Pipe for ReadDirectory<'a, 'file> {
    type In = ();
    type Out = SourceConfig<'a, 'file>;
    type Err = InteropError;

    fn call(&self, (): ()) -> impl core::future::Future<Output = Result<Self::Out, Self::Err>> {
        core::future::ready(Ok(SourceConfig {
            shards: self.0,
            mapped_bytes: self
                .0
                .iter()
                .try_fold(0usize, |n, (_, file, _)| n.checked_add(file.len())),
            tensors: self
                .0
                .iter()
                .map(|(manifest, _, _)| manifest.tensors.len())
                .sum(),
        }))
    }
}

/// Only validation can issue this gate. Keep the exact program and profile
/// with the immutable source so neither can change between the two passes.
struct ValidatedConfig<'a, 'file> {
    joins: alloc::vec::Vec<super::affine_gate::RowJoin<'a, 'file>>,
    mapped_bytes: usize,
    shard_count: usize,
}

/// The consumer owns this cursor. No task, queue or lock is needed to
/// pause between requests. The checkpoint bytes remain borrowed.
struct ShardPipe<'a, 'file> {
    store: Option<crate::weight_store::PackedStore<'a>>,
    precision: &'a [crate::serving::WeightPrecisionRule<'a>],
    shards: &'a [HfShard<'file>],
    remaining: core::cell::Cell<&'a [HfShard<'file>]>,
    consumers: super::Consumers<'a>,
    binding: &'a BindingProfile,
}

impl<'a, 'file> SourceConfig<'a, 'file> {
    fn validate(
        self,
        program: &'a [Op],
        binding: &'a BindingProfile,
    ) -> Result<(ValidatedConfig<'a, 'file>, ShardPipe<'a, 'file>), InteropError> {
        let mapped_bytes =
            self.mapped_bytes
                .ok_or_else(|| InteropError::SafetensorsDataRangeInvalid {
                    tensor: "<directory>".into(),
                    reason: "mapped size exceeds address space",
                })?;
        let consumers = super::consumers_of(program);
        let mut joins = alloc::vec::Vec::new();
        for (index, op) in program.iter().enumerate() {
            let Op::Input {
                name: Some(name), shape, ..
            } = op
            else {
                continue;
            };
            if !name.as_bytes().ends_with(WEIGHT_SUFFIX) {
                continue;
            }
            let mut owners = self
                .shards
                .iter()
                .filter(|(m, _, _)| stores(m, binding, name));
            if self.tensors == 0 || owners.next().is_none() {
                if let Some((from, prefix, columns)) =
                    binding.aliases_for(name).find_map(|(rule, prefix)| match rule {
                        TensorAlias::Join { from, .. } => Some((from, prefix, false)),
                        TensorAlias::Columns { from, .. } => Some((from, prefix, true)),
                        _ => None,
                    })
                {
                    let role = super::role_of(program, &consumers, index, name, shape)?;
                    joins.push(super::affine_gate::RowJoin::read(
                        self.shards, name, shape, role, prefix, from, columns,
                    )?);
                    continue;
                }
                return Err(InteropError::UnknownTensor {
                    name: String::from(name.as_str()),
                });
            }
            if owners.next().is_some() {
                return Err(InteropError::SafetensorsBindingUnsupported {
                    leaf: name.as_str().into(),
                    feature: "multiple shards supply the same leaf".into(),
                });
            }
        }
        for (manifest, bytes, start) in self.shards {
            super::validate_safetensors_data_ranges(manifest, bytes, *start)?;
            super::visit_program_views(
                self.shards,
                (manifest, bytes, *start),
                &consumers,
                binding,
                &[],
                |item| {
                    if let super::ProgramView::Stack(leaf, shape) = item {
                        super::moe_stack_source(manifest, binding, leaf, shape)?;
                    }
                    Ok(())
                },
            )?;
        }
        Ok((
            ValidatedConfig {
                joins,
                mapped_bytes,
                shard_count: self.shards.len(),
            },
            ShardPipe {
                store: None,
                precision: &[],
                shards: self.shards,
                remaining: core::cell::Cell::new(self.shards),
                consumers,
                binding,
            },
        ))
    }
}

fn absorb<'file>(into: &mut BoundWeights<'file>, from: BoundWeights<'file>) {
    into.resident_bytes += from.resident_bytes;
    into.owned.extend(from.owned);
    into.packed.extend(from.packed);
    into.packed_owned.extend(from.packed_owned);
    into.expert_ranges.extend(from.expert_ranges);
}

fn contiguous_expert_stacks<'file>(weights: &mut BoundWeights<'file>) {
    let ranges = core::mem::take(&mut weights.expert_ranges);
    for (name, parts, codec) in ranges {
        let bytes = parts.concat();
        weights.resident_bytes += bytes.len();
        weights.packed_owned.push((name, bytes.into(), codec));
    }
}

impl<'file> Pipe for ShardPipe<'_, 'file> {
    type In = ();
    type Out = Option<BoundWeights<'file>>;
    type Err = InteropError;

    async fn call(&self, (): ()) -> Result<Self::Out, Self::Err> {
        let Some(((manifest, bytes, start), rest)) = self.remaining.get().split_first() else {
            return Ok(None);
        };
        // Stop on a bind error. Never skip a failed shard on the next pull.
        self.remaining.set(&[]);
        let bound = bind_sources(
            self.shards,
            (manifest, bytes, *start),
            &self.consumers,
            self.binding,
            &[],
            self.precision,
            self.store.as_ref(),
        )?;
        self.remaining.set(rest);
        Ok(Some(bound))
    }
}

/// Binds every weight leaf of `program` out of `shards`.
///
/// # Errors
///
/// [`InteropError::UnknownTensor`] naming a `.weight` leaf no shard stores;
/// whatever [`super::bind_safetensors_program_leaves`] can fail with.
pub fn bind_safetensors_shards<'file>(
    shards: &[HfShard<'file>],
    program: &[Op],
    binding: &BindingProfile,
) -> Result<BoundWeights<'file>, InteropError> {
    bind_with_advice(shards, program, binding, |_| {})
}

/// Queue a read only when consuming a validated shard with program inputs.
/// Pure bind callers supply a no-op. The serving loader supplies OS advice.
pub(crate) fn bind_with_advice<'file>(
    shards: &[HfShard<'file>],
    program: &[Op],
    binding: &BindingProfile,
    advise: impl FnMut(&[u8]),
) -> Result<BoundWeights<'file>, InteropError> {
    bind_configured_shards(shards, program, binding, &[], None, &[], advise)
}

pub(crate) fn bind_configured_shards<'file>(
    shards: &[HfShard<'file>],
    program: &[Op],
    binding: &BindingProfile,
    precision: &[crate::serving::WeightPrecisionRule<'_>],
    prior: Option<&BoundWeights<'_>>,
    mappings: &[crate::CheckpointMapping],
    mut advise: impl FnMut(&[u8]),
) -> Result<BoundWeights<'file>, InteropError> {
    proxima_primitives::driver::block_on(async {
        let config = ReadDirectory(shards).call(()).await?;
        let (validated, mut pipe) = config.validate(program, binding)?;
        pipe.precision = precision;
        pipe.store = crate::weight_store::PackedStore::configured();
        let mut read_source = true;
        if let Some(store) = &mut pipe.store {
            read_source = !store.attach(mappings, validated.mapped_bytes);
        }
        if let (Some(store), Some(weights)) = (&pipe.store, prior) {
            store.account_for(weights.packed_owned().iter().map(|(_, bytes, _)| bytes));
        }
        let mut merged = BoundWeights::new(precision);
        super::affine_gate::bind_constants(shards, program, binding, &mut merged)?;
        for join in validated.joins {
            join.bind(&mut merged)?;
        }
        let mut consumed = 0;
        while let Some((manifest, bytes, _)) = pipe.remaining.get().first() {
            if read_source && program.iter().any(|op| {
                matches!(op, Op::Input { name: Some(name), .. } if stores(manifest, binding, name))
            }) {
                advise(bytes);
            }
            let Some(weights) = pipe.call(()).await? else {
                break;
            };
            absorb(&mut merged, weights);
            consumed += 1;
        }
        debug_assert_eq!(consumed, validated.shard_count);
        debug_assert!(merged.resident_bytes >= validated.mapped_bytes);
        contiguous_expert_stacks(&mut merged);
        Ok(merged)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use proxima_numeric::DType;
    use proxima_primitives::pipe::sans_io::Outcome;
    use proxima_safetensors::{SafetensorsModel, SafetensorsParser, TensorPayload, write_complete};
    use proxima_tensor::op::Extent;

    use super::*;
    use crate::profiles::binding_profile;

    const REAL_BF16_TENSOR: &str = "tests/fixtures/mlx-reference/gemma4-e2b/plain/language_model.model.layers.0.self_attn.k_proj.weight.bf16.bin";
    const EMBEDDING_NAME: &str = "language_model.model.embed_tokens.weight";
    const NORM_NAME: &str = "language_model.model.norm.weight";
    const NORM_WIDTH: usize = 1536;

    fn real_bytes() -> Vec<u8> {
        std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(REAL_BF16_TENSOR))
            .expect("vendored gemma4 k_proj bf16 tensor")
    }

    fn shard_file(name: &str, shape: &[u64], data: &[u8]) -> (Vec<u8>, Manifest, u64) {
        let file = write_complete(&SafetensorsModel {
            tensors: vec![TensorPayload {
                name: name.into(),
                dtype: DType::BFLOAT16,
                shape: shape.to_vec(),
                data,
            }],
            metadata: BTreeMap::new(),
        })
        .expect("writes a real safetensors buffer");
        let data_start = 8 + u64::from_le_bytes(file[..8].try_into().expect("8-byte prefix"));
        let mut parser = SafetensorsParser::new();
        parser.feed(&file[..data_start as usize]);
        let Outcome::Event(manifest) = parser.poll().expect("header parses") else {
            panic!("a complete header must produce a manifest");
        };
        let manifest = manifest.clone();
        (file, manifest, data_start)
    }

    fn leaf(program: &mut Vec<Op>, name: &str, shape: &[u32]) {
        program.push(Op::Input {
            dtype: DType::FLOAT32,
            shape: shape.iter().map(|axis| Extent::Static(*axis)).collect(),
            name: Some(name.into()),
        });
    }

    fn program() -> Vec<Op> {
        let mut program = Vec::new();
        leaf(&mut program, "ids", &[4]);
        leaf(&mut program, "token_embd.weight", &[256, 1536]);
        leaf(&mut program, "output_norm.weight", &[1536]);
        program
    }

    #[test]
    fn config_gates_all_shards_before_any_binding() {
        use proxima_primitives::driver::block_on;
        let (first, one, start) = shard_file("first.weight", &[1], &[128, 63]);
        let (last, two, end) = shard_file("last.weight", &[1], &[0, 64]);
        let mut program = Vec::new();
        leaf(&mut program, "first.weight", &[1]);
        leaf(&mut program, "last.weight", &[1]);
        let binding = BindingProfile::default();
        let shards = [(one, first.as_slice(), start), (two, last.as_slice(), end)];
        let config = block_on(ReadDirectory(&shards).call(())).unwrap();
        assert_eq!(config.tensors, 2);
        assert_eq!(config.mapped_bytes, Some(first.len() + last.len()));
        let (validated, pipe) = config.validate(&program, &binding).unwrap();
        assert_eq!(validated.shard_count, 2);
        for name in ["first.weight", "last.weight"] {
            let bound = block_on(pipe.call(())).unwrap().unwrap();
            assert_eq!(bound.owned().len(), 1);
            assert_eq!(bound.owned()[0].0, name);
        }
        assert!(block_on(pipe.call(())).unwrap().is_none());
        assert!(block_on(pipe.call(())).unwrap().is_none());
        let (unrelated, other, offset) = shard_file("unused.weight", &[1], &[0, 0]);
        let mut reads = Vec::new();
        let [a, b] = shards;
        let mut shards = [a, (other, unrelated.as_slice(), offset), b];
        bind_with_advice(&shards, &program, &binding, |bytes| {
            reads.push(bytes.as_ptr())
        })
        .unwrap();
        assert_eq!(reads, [first.as_ptr(), last.as_ptr()]);
        shards[2].1 = &last[..last.len() - 1];
        let result = bind_with_advice(&shards, &program, &binding, |_| panic!("premature advice"));
        assert!(result.is_err());
        let config = block_on(ReadDirectory(&shards).call(())).unwrap();
        assert!(matches!(
            config.validate(&program, &binding),
            Err(InteropError::SafetensorsDataRangeInvalid { .. })
        ));
        assert!(matches!(
            bind_safetensors_shards(&shards, &program, &binding),
            Err(InteropError::SafetensorsDataRangeInvalid { .. })
        ));
    }

    #[test]
    fn each_leaf_binds_from_the_shard_that_stores_it_and_runtime_inputs_need_no_shard() {
        let data = real_bytes();
        let (first_file, first_manifest, first_start) =
            shard_file(EMBEDDING_NAME, &[256, 1536], &data);
        let (second_file, second_manifest, second_start) =
            shard_file(NORM_NAME, &[1536], &data[..NORM_WIDTH * 2]);
        let shards: Vec<HfShard<'_>> = vec![
            (first_manifest, &first_file[..], first_start),
            (second_manifest, &second_file[..], second_start),
        ];

        let bound =
            bind_safetensors_shards(&shards, &program(), &binding_profile("gemma4").unwrap())
                .expect("both leaves are stored somewhere");

        let names: Vec<&str> = bound
            .owned()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, ["token_embd.weight", "output_norm.weight"]);
        assert_eq!(bound.owned()[0].1.len(), 256 * 1536);
        assert_eq!(bound.owned()[1].1.len(), NORM_WIDTH);
    }

    #[test]
    fn a_weight_leaf_no_shard_stores_is_reported_by_name() {
        let data = real_bytes();
        let (file, manifest, start) = shard_file(EMBEDDING_NAME, &[256, 1536], &data);
        let shards: Vec<HfShard<'_>> = vec![(manifest, &file[..], start)];

        let outcome =
            bind_safetensors_shards(&shards, &program(), &binding_profile("gemma4").unwrap());

        assert!(
            matches!(&outcome, Err(InteropError::UnknownTensor { name }) if name == "output_norm.weight"),
            "output_norm.weight is stored in no shard"
        );
    }

    #[test]
    fn per_expert_ranges_of_a_fused_tensor_become_one_contiguous_stack() {
        let data = real_bytes();
        let ranges: Vec<&[u8]> = vec![&data[..64], &data[128..192], &data[256..320]];
        let mut weights = BoundWeights::new(&[]);
        weights.expert_ranges.push((
            "blk.0.ffn_gate_exps.weight".into(),
            ranges,
            crate::Codec::BFloat16,
        ));

        contiguous_expert_stacks(&mut weights);

        let expected: Vec<u8> = [&data[..64], &data[128..192], &data[256..320]].concat();
        assert!(weights.expert_ranges.is_empty());
        assert_eq!(weights.packed_owned.len(), 1);
        assert_eq!(weights.packed_owned[0].1, expected);
        assert_eq!(weights.resident_bytes, 192);
    }
}
