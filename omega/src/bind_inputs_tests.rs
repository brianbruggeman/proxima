use alloc::borrow::Cow;

use proxima_numeric::{DType, NumericPolicy, Numerics};
use proxima_tensor::bind::{LeafFormats, narrow_accumulations};
use proxima_tensor::spec::{elementwise, non_causal_attention_halves, reduce_like};
use proxima_tensor::test_support::widened_sum_of_squares;
use proxima_tensor::{
    AxisTerm, Executes, Extent, IndexMap, NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp,
    TensorError, append, cpu::TypedBuffer, infer, map,
};

use super::{BindConfig, bind_inputs, bind_lowered, binding_policy, configured_policy};
use crate::config::DenseMmaInputLayout;
use crate::lowering::Codec;

const PACKED_WEIGHT_ELEMENTS: usize = 256;

fn input(program: &mut Vec<Op>, dtype: DType, extents: &[u32]) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape: extents
                .iter()
                .map(|extent| Extent::Static(*extent))
                .collect(),
            name: None,
        },
    )
}

fn contraction_program(
    dtype: DType,
    tokens: u32,
    out_dim: u32,
    in_dim: u32,
) -> Result<Vec<Op>, TensorError> {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[tokens, in_dim]);
    let weight = input(&mut program, dtype, &[out_dim, in_dim]);
    let product = elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        &[(weight, "ok->tok"), (activation, "tk->tok")],
    )?;
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "tok->tok",
        "to->tok",
    )?;
    Ok(program)
}

fn long_sum_program(dtype: DType) -> Result<Vec<Op>, TensorError> {
    let mut program = Vec::new();
    let rows = input(&mut program, dtype, &[4, 4096]);
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        rows,
        "rk->rk",
        "r->rk",
    )?;
    Ok(program)
}

fn attention_program(dtype: DType) -> Result<Vec<Op>, TensorError> {
    let mut program = Vec::new();
    let q_even = input(&mut program, dtype, &[2, 1, 4]);
    let q_odd = input(&mut program, dtype, &[2, 1, 4]);
    let k_even = input(&mut program, dtype, &[8, 1, 4]);
    let k_odd = input(&mut program, dtype, &[8, 1, 4]);
    let value = input(&mut program, dtype, &[8, 1, 4]);
    let scale = append(
        &mut program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value: 0.5,
        },
    );
    non_causal_attention_halves(&mut program, q_even, q_odd, k_even, k_odd, value, scale)?;
    Ok(program)
}

struct Fixture {
    name: String,
    program: Vec<Op>,
    packed: Option<Codec>,
    island: bool,
}

fn fixtures(dtype: DType) -> Result<Vec<Fixture>, TensorError> {
    let plain = |name: &str, program, island| Fixture {
        name: name.into(),
        program,
        packed: None,
        island,
    };
    let mut fixtures = vec![
        plain("dense", contraction_program(dtype, 16, 16, 16)?, false),
        plain("reduce", long_sum_program(dtype)?, false),
        plain("attention", attention_program(dtype)?, false),
        plain(
            "widened island",
            widened_sum_of_squares(4, 16).program,
            true,
        ),
    ];
    let packed_program = contraction_program(dtype, 4, 4, PACKED_WEIGHT_ELEMENTS as u32)?;
    fixtures.extend(
        Codec::every()
            .filter(|codec| codec.elements_per_block() > 1)
            .filter(|codec| codec.packed_len(PACKED_WEIGHT_ELEMENTS).is_some())
            .map(|codec| Fixture {
                name: format!("packed {codec:?}"),
                program: packed_program.clone(),
                packed: Some(codec),
                island: false,
            }),
    );
    Ok(fixtures)
}

struct Source {
    name: &'static str,
    facts: Executes,
    pre_narrows: bool,
    fuse_knobs: Vec<Option<bool>>,
    configured: bool,
}

fn sources(skipped: &mut Vec<String>) -> Vec<Source> {
    let mut sources = Vec::new();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        sources.push(Source {
            name: "metal",
            facts: crate::msl::executes_for(&crate::msl::EmitKnobs::default()),
            pre_narrows: true,
            fuse_knobs: vec![Some(true), Some(false)],
            configured: false,
        });
        skipped.push("metal x configured: its bind never takes the dense layout".into());
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    skipped.push("metal: not compiled for this target".into());
    #[cfg(feature = "wgpu-backend")]
    {
        sources.push(Source {
            name: "wgsl base",
            facts: crate::wgpu_driver::executes(),
            pre_narrows: false,
            fuse_knobs: vec![None],
            configured: true,
        });
        match crate::wgpu_driver::probe_adapter() {
            Ok((_, caps)) => sources.push(Source {
                name: "wgsl probed",
                facts: crate::wgpu_driver::executes_for_caps(&caps),
                pre_narrows: false,
                fuse_knobs: vec![None],
                configured: true,
            }),
            Err(error) => skipped.push(format!("wgsl probed: no adapter ({error})")),
        }
    }
    #[cfg(not(feature = "wgpu-backend"))]
    skipped.push("wgsl: wgpu-backend not compiled".into());
    #[cfg(feature = "cuda")]
    for (name, target) in [
        ("cuda", crate::cuda::target::Target::CUDA),
        ("hip", crate::cuda::target::Target::HIP),
    ] {
        sources.push(Source {
            name,
            facts: crate::cuda::executes(&target),
            pre_narrows: false,
            fuse_knobs: vec![None],
            configured: true,
        });
    }
    #[cfg(not(feature = "cuda"))]
    skipped.push("cuda/hip: cuda not compiled".into());
    sources
}

fn old_assembly<'a>(
    program: &'a [Op],
    held: NumericPolicy,
    source: &Source,
    fuse: Option<bool>,
    formats: &'a LeafFormats,
) -> (Cow<'a, [Op]>, BindConfig<'a>) {
    if !source.pre_narrows {
        return (Cow::Borrowed(program), BindConfig::new(held, true, formats));
    }
    let binding = binding_policy(held, &source.facts);
    let narrowed = narrow_accumulations(program, binding);
    let config = BindConfig::new(binding, true, formats)
        .with_fused_cached_attention(fuse.unwrap_or(binding.reassociation));
    #[cfg(feature = "top-fraction-fusion")]
    let config = config.with_top_fraction(crate::sized::SELECTION_TOP_FRACTION_MIN_ROWS);
    (narrowed, config)
}

#[test]
fn a_gather_past_the_device_word_is_refused_on_the_gpu() {
    let numerics = Numerics::default();
    let dense = numerics
        .activation
        .to_dtype()
        .expect("the reference activation has a dtype");
    let word = numerics
        .activation
        .one_element_float_layout()
        .expect("the reference activation is one scalar layout");
    let index_dtype = TypedBuffer::Int32(Vec::new()).dtype();
    let mut program = Vec::new();
    let table = input(&mut program, dense, &[16_777_224]);
    let indices = input(&mut program, index_dtype, &[4]);
    append(
        &mut program,
        Op::Elementwise {
            dtype: dense,
            body: ScalarOp::Negate,
            operands: vec![(
                table,
                IndexMap::Computed {
                    indices,
                    index_map: map::projection(1, &[0]),
                    base: map::IndexPattern {
                        iter_rank: 1,
                        axes: vec![map::AxisIndex {
                            terms: core::iter::once(AxisTerm::projection(0)).collect(),
                            offset: 0,
                            len: None,
                        }],
                    },
                    gathered_dim: 0,
                },
            )],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("the gather infers");
    let facts = Executes::CPU.with_word_layout(Some(word));

    let rejection = crate::block_contract::reject_inexact_gather_extent(&program, &shapes, &facts);

    assert!(
        matches!(
            rejection,
            Err(TensorError::GatherExtentExceedsDeviceWord { node, extent })
                if node == NodeId(2) && extent == 16_777_224
        ),
        "{rejection:?}"
    );
}

#[test]
fn the_shared_bind_inputs_equal_each_planners_own() {
    let numerics = [
        NumericPolicy::default(),
        NumericPolicy::bit_exact(),
        NumericPolicy::llama_relaxed(),
    ];
    let dtype = Codec::default()
        .to_dtype()
        .expect("the default format is a scalar");
    let mut skipped = Vec::new();
    let sources = sources(&mut skipped);
    let mut compared = 0usize;
    let mut island_changes = Vec::new();
    for source in &sources {
        for fixture in fixtures(dtype).expect("fixtures build") {
            let shapes = infer(&fixture.program, &[]).expect("fixture infers");
            let inputs: Vec<Vec<_>> = fixture
                .program
                .iter()
                .enumerate()
                .filter(|(_, op)| matches!(op, Op::Input { .. }))
                .map(|(position, _)| {
                    vec![0.0; shapes.of(NodeId(position as u32)).iter().product::<u64>() as usize]
                })
                .collect();
            let packed_len = fixture
                .packed
                .zip(inputs.last())
                .and_then(|(codec, last)| codec.packed_len(last.len()))
                .unwrap_or(0);
            let packed = vec![0u8; packed_len];
            let last = inputs.len().saturating_sub(1);
            let blocks: Vec<QuantizedBlock<'_>> = inputs
                .iter()
                .enumerate()
                .map(|(index, data)| match fixture.packed {
                    Some(codec) if index == last => QuantizedBlock::Packed {
                        codec,
                        bytes: &packed,
                    },
                    _ => QuantizedBlock::from(data.as_slice()),
                })
                .collect();
            let layouts: Vec<Option<DenseMmaInputLayout>> = if source.configured {
                vec![None, Some(DenseMmaInputLayout::derived())]
            } else {
                vec![None]
            };
            for numeric in numerics {
                for layout in &layouts {
                    for fuse in &source.fuse_knobs {
                        let held = layout.map_or(numeric, |layout| {
                            configured_policy(numeric, layout, &source.facts)
                        });
                        let no_formats = LeafFormats::none();
                        let (old_program, old_config) =
                            old_assembly(&fixture.program, held, source, *fuse, &no_formats);
                        let (new_program, new_config) = bind_inputs(
                            &fixture.program,
                            (numeric, *layout),
                            (true, *fuse),
                            None,
                            &no_formats,
                            &source.facts,
                        );
                        let label = format!(
                            "{} / {} / layout {layout:?} / fuse {fuse:?} / {numeric:?}",
                            source.name, fixture.name
                        );
                        assert_eq!(
                            binding_policy(old_config.numeric, &source.facts),
                            new_config.numeric,
                            "{label}: numeric"
                        );
                        assert_eq!(old_config.allow_fusion, new_config.allow_fusion, "{label}");
                        assert_eq!(
                            old_config.fuse_cached_attention, new_config.fuse_cached_attention,
                            "{label}: fuse_cached_attention"
                        );
                        assert_eq!(
                            old_config.activation_storage, new_config.activation_storage,
                            "{label}"
                        );
                        assert_eq!(
                            old_config.top_fraction_min_rows, new_config.top_fraction_min_rows,
                            "{label}: top_fraction_min_rows"
                        );
                        if fixture.island && !source.pre_narrows && old_program != new_program {
                            island_changes.push(label.clone());
                        } else {
                            assert_eq!(old_program, new_program, "{label}: program");
                        }
                        let old_bound = bind_lowered::<TensorError>(
                            &old_program,
                            &[],
                            &blocks,
                            &[],
                            &old_config,
                            &source.facts,
                            |_| Ok(()),
                        );
                        let new_bound = bind_lowered::<TensorError>(
                            &new_program,
                            &[],
                            &blocks,
                            &[],
                            &new_config,
                            &source.facts,
                            |_| Ok(()),
                        );
                        match (old_bound, new_bound) {
                            (Ok((old, ..)), Ok((new, ..))) => {
                                assert_eq!(old.resolved, new.resolved, "{label}: bound ops");
                            }
                            (Err(old), Err(new)) => {
                                assert_eq!(old.to_string(), new.to_string(), "{label}: refusal");
                            }
                            (old, new) => panic!(
                                "{label}: old {:?} vs new {:?}",
                                old.map(|_| "ok"),
                                new.map(|_| "ok")
                            ),
                        }
                        compared += 1;
                    }
                }
            }
        }
    }
    println!("compared {compared} cases over {} sources", sources.len());
    println!("skipped: {skipped:?}");
    println!("island program changed for a non-pre-narrowing planner: {island_changes:?}");
    assert!(compared > 0, "no case compared anything");
}

#[test]
fn bind_inputs_states_the_top_fraction_threshold_from_the_facts() {
    let formats = LeafFormats::none();
    let dtype = Codec::default()
        .to_dtype()
        .expect("the default format is a scalar");
    let program = long_sum_program(dtype).expect("fixture builds");
    let stated = Executes::BASE.with_top_fraction_min_rows(Some(8));
    let (_, with_fact) = bind_inputs(
        &program,
        (NumericPolicy::default(), None),
        (true, None),
        None,
        &formats,
        &stated,
    );
    let (_, without) = bind_inputs(
        &program,
        (NumericPolicy::default(), None),
        (true, None),
        None,
        &formats,
        &Executes::BASE,
    );
    assert_eq!(with_fact.top_fraction_min_rows, Some(8));
    assert_eq!(without.top_fraction_min_rows, None);
}

#[cfg(proxima_lower_front)]
#[derive(Clone, Copy, Debug)]
enum Planner {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
    #[cfg(feature = "wgpu-backend")]
    Wgsl,
    #[cfg(feature = "cuda-driver")]
    Cuda,
}

#[cfg(proxima_lower_front)]
struct FrontCase<'a> {
    label: String,
    program: &'a [Op],
    blocks: Vec<QuantizedBlock<'a>>,
    outputs: Vec<NodeId>,
    placed: Vec<NodeId>,
}

#[cfg(proxima_lower_front)]
fn blocks_with_packed_last<'a, T>(
    data: &'a [Vec<T>],
    packed: Option<Codec>,
    bytes: &'a [u8],
) -> Vec<QuantizedBlock<'a>>
where
    QuantizedBlock<'a>: From<&'a [T]>,
{
    let last = data.len().saturating_sub(1);
    data.iter()
        .enumerate()
        .map(|(index, values)| match packed {
            Some(codec) if index == last => QuantizedBlock::Packed { codec, bytes },
            _ => QuantizedBlock::from(values.as_slice()),
        })
        .collect()
}

#[cfg(proxima_lower_front)]
fn expected_elements_of(shape: &[u64]) -> Option<usize> {
    shape.iter().try_fold(1_usize, |count, extent| {
        count.checked_mul(usize::try_from(*extent).ok()?)
    })
}

// the sequence `plan_metal_blocks` ran before the shared front, with its own block checks
#[cfg(all(feature = "metal", target_os = "macos"))]
fn old_metal(
    case: &FrontCase<'_>,
    facts: &Executes,
) -> Result<Vec<proxima_tensor::BoundOp>, String> {
    use crate::metal::MetalError;
    let no_formats = LeafFormats::none();
    let (narrowed, config) = bind_inputs(
        case.program,
        (NumericPolicy::default(), None),
        (true, Some(true)),
        None,
        &no_formats,
        facts,
    );
    let contract = |shapes: &proxima_tensor::Shapes| -> Result<(), MetalError> {
        let block_nodes = proxima_tensor::block_node_ids(&narrowed);
        if case.blocks.len() != block_nodes.len() {
            return Err(TensorError::InputCountMismatch {
                expected: block_nodes.len(),
                found: case.blocks.len(),
            }
            .into());
        }
        for (node, block) in block_nodes.iter().zip(case.blocks.iter()) {
            if case.placed.contains(node) {
                continue;
            }
            let expected =
                expected_elements_of(shapes.of(*node)).ok_or(MetalError::ResourceOverflow {
                    field: "input_elements",
                })?;
            let found = block.element_count()?;
            let partial_group = match block {
                QuantizedBlock::Packed {
                    codec: codec @ Codec::Scalar(_),
                    ..
                } => usize::from(codec.packed_elements()).saturating_sub(1),
                _ => 0,
            };
            if found < expected || found - expected > partial_group {
                return Err(TensorError::InputSizeMismatch {
                    node: *node,
                    expected,
                    found,
                }
                .into());
            }
        }
        let formats = LeafFormats::from_blocks(&narrowed, &case.blocks);
        crate::block_contract::validate_bind_inputs(
            &narrowed,
            &block_nodes,
            &formats,
            &case.outputs,
            facts,
        )?;
        Ok(())
    };
    bind_lowered::<MetalError>(
        &narrowed,
        &[],
        &case.blocks,
        &case.outputs,
        &config,
        facts,
        contract,
    )
    .map(|(bound, ..)| bound.resolved)
    .map_err(|error| crate::metal::refuse_unrenderable(error, &narrowed, &case.blocks).to_string())
}

// the sequence `plan_wgpu_blocks` ran before the shared front, with its own block check
#[cfg(feature = "wgpu-backend")]
fn old_wgsl(
    case: &FrontCase<'_>,
    facts: &Executes,
) -> Result<Vec<proxima_tensor::BoundOp>, String> {
    use crate::wgpu_driver::WgpuError;
    let no_formats = LeafFormats::none();
    let (narrowed, config) = bind_inputs(
        case.program,
        (NumericPolicy::default(), None),
        (true, None),
        None,
        &no_formats,
        facts,
    );
    let contract = |shapes: &proxima_tensor::Shapes| -> Result<(), WgpuError> {
        let block_nodes = proxima_tensor::block_node_ids(&narrowed);
        if case.blocks.len() != block_nodes.len() {
            return Err(TensorError::InputCountMismatch {
                expected: block_nodes.len(),
                found: case.blocks.len(),
            }
            .into());
        }
        for (node, block) in block_nodes.iter().zip(case.blocks.iter()) {
            let expected =
                expected_elements_of(shapes.of(*node)).ok_or(WgpuError::ResourceOverflow)?;
            let found = block.element_count()?;
            if found != expected {
                return Err(TensorError::InputSizeMismatch {
                    node: *node,
                    expected,
                    found,
                }
                .into());
            }
        }
        Ok(())
    };
    bind_lowered::<WgpuError>(
        &narrowed,
        &[],
        &case.blocks,
        &case.outputs,
        &config,
        facts,
        contract,
    )
    .map(|(bound, ..)| bound.resolved)
    .map_err(|error| error.to_string())
}

// the sequence `plan_cuda_blocks` ran before the shared front, for a configured plan
#[cfg(feature = "cuda-driver")]
fn old_cuda(
    case: &FrontCase<'_>,
    facts: &Executes,
) -> Result<Vec<proxima_tensor::BoundOp>, String> {
    use crate::cuda_driver::CudaDriverError;
    let no_formats = LeafFormats::none();
    let (narrowed, config) = bind_inputs(
        case.program,
        (NumericPolicy::default(), None),
        (true, None),
        None,
        &no_formats,
        facts,
    );
    let contract = |shapes: &proxima_tensor::Shapes| -> Result<(), CudaDriverError> {
        let block_nodes = proxima_tensor::block_node_ids(&narrowed);
        for (node, block) in block_nodes.iter().zip(&case.blocks) {
            let expected =
                expected_elements_of(shapes.of(*node)).ok_or(CudaDriverError::ResourceOverflow)?;
            let found =
                block
                    .element_count()
                    .map_err(|_| CudaDriverError::InputContractChanged {
                        node: NodeId(0),
                        reason: "malformed packed input",
                    })?;
            if found != expected {
                return Err(CudaDriverError::InputContractChanged {
                    node: *node,
                    reason: "element count does not match the planned shape",
                });
            }
        }
        Ok(())
    };
    bind_lowered::<CudaDriverError>(
        &narrowed,
        &[],
        &case.blocks,
        &case.outputs,
        &config,
        facts,
        contract,
    )
    .map(|(bound, ..)| bound.resolved)
    .map_err(|error| error.to_string())
}

#[cfg(proxima_lower_front)]
fn new_front(
    planner: Planner,
    case: &FrontCase<'_>,
    facts: &Executes,
) -> Result<Vec<proxima_tensor::BoundOp>, String> {
    let fuse_cached = match planner {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Planner::Metal => Some(true),
        #[cfg(any(feature = "wgpu-backend", feature = "cuda-driver"))]
        #[allow(unreachable_patterns)] // the arms present depend on the compiled drivers
        _ => None,
    };
    let lowered = super::lower_for(
        case.program,
        &[],
        &case.blocks,
        &case.outputs,
        (NumericPolicy::default(), None),
        (true, fuse_cached),
        None,
        Some(&case.placed),
        facts,
    );
    let ops = lowered.map(|(_, (bound, ..))| bound.resolved);
    match planner {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Planner::Metal => ops.map_err(|error| {
            crate::metal::refuse_unrenderable(error.into(), case.program, &case.blocks).to_string()
        }),
        #[cfg(feature = "wgpu-backend")]
        Planner::Wgsl => {
            ops.map_err(|error| crate::wgpu_driver::WgpuError::from(error).to_string())
        }
        #[cfg(feature = "cuda-driver")]
        Planner::Cuda => {
            ops.map_err(|error| crate::cuda_driver::CudaDriverError::from(error).to_string())
        }
    }
}

#[cfg(proxima_lower_front)]
#[test]
fn the_shared_front_lowers_exactly_as_each_planner_did() {
    let dtype = Codec::default()
        .to_dtype()
        .expect("the default format is a scalar");
    let mut skipped: Vec<String> = Vec::new();
    let mut planners: Vec<(Planner, &str, Executes)> = Vec::new();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    planners.extend([(
        Planner::Metal,
        "metal",
        crate::msl::executes_for(&crate::msl::EmitKnobs::default()),
    )]);
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    skipped.push("metal: not compiled for this target".into());
    #[cfg(feature = "wgpu-backend")]
    match crate::wgpu_driver::probe_adapter() {
        Ok((_, caps)) => planners.push((
            Planner::Wgsl,
            "wgsl",
            crate::wgpu_driver::executes_for_caps(&caps),
        )),
        Err(error) => skipped.push(format!("wgsl: no adapter ({error})")),
    }
    #[cfg(not(feature = "wgpu-backend"))]
    skipped.push("wgsl: wgpu-backend not compiled".into());
    #[cfg(feature = "cuda-driver")]
    {
        planners.push((
            Planner::Cuda,
            "cuda grant",
            crate::cuda::executes(&crate::cuda::target::Target::CUDA),
        ));
        skipped.push("cuda: compared on the target grant, no runtime opened".into());
    }
    #[cfg(not(feature = "cuda-driver"))]
    skipped.push("cuda: cuda-driver not compiled".into());

    let mut compared = 0usize;
    let mut refused = 0usize;
    for fixture in fixtures(dtype).expect("fixtures build") {
        if let Some(codec) = fixture.packed {
            let two_level = matches!(codec, Codec::Block(layout) if layout.sub.is_some());
            if !two_level {
                continue;
            }
            println!("packed fixture: {}", fixture.name);
        }
        let shapes = infer(&fixture.program, &[]).expect("fixture infers");
        let inputs: Vec<Vec<_>> = fixture
            .program
            .iter()
            .enumerate()
            .filter(|(_, op)| matches!(op, Op::Input { .. }))
            .map(|(position, _)| {
                vec![0.0; shapes.of(NodeId(position as u32)).iter().product::<u64>() as usize]
            })
            .collect();
        let packed_len = fixture
            .packed
            .zip(inputs.last())
            .and_then(|(codec, last)| codec.packed_len(last.len()))
            .unwrap_or(0);
        let packed = vec![0u8; packed_len];
        let first = NodeId(
            fixture
                .program
                .iter()
                .position(|op| matches!(op, Op::Input { .. }))
                .expect("fixture has an input") as u32,
        );
        let mut truncated = inputs.clone();
        if let Some(head) = truncated.first_mut() {
            head.pop();
        }
        let case_of = |label: &str, blocks, outputs, placed| FrontCase {
            label: format!("{} / {label}", fixture.name),
            program: &fixture.program,
            blocks,
            outputs,
            placed,
        };
        let whole = blocks_with_packed_last(&inputs, fixture.packed, &packed);
        let clipped = blocks_with_packed_last(&truncated, fixture.packed, &packed);
        let mut cases = vec![case_of(
            "well formed",
            whole.clone(),
            Vec::new(),
            Vec::new(),
        )];
        if fixture.name == "dense" {
            let mut short = whole.clone();
            short.pop();
            cases.push(case_of(
                "block count mismatch",
                short,
                Vec::new(),
                Vec::new(),
            ));
            cases.push(case_of(
                "wrong element count",
                clipped.clone(),
                Vec::new(),
                Vec::new(),
            ));
            cases.push(case_of(
                "unknown output",
                whole.clone(),
                vec![NodeId(999)],
                Vec::new(),
            ));
            cases.push(case_of(
                "placed input",
                clipped.clone(),
                Vec::new(),
                vec![first],
            ));
        }
        for case in &cases {
            for (planner, name, facts) in &planners {
                let own = FrontCase {
                    label: case.label.clone(),
                    program: case.program,
                    blocks: case.blocks.clone(),
                    outputs: case.outputs.clone(),
                    placed: match planner {
                        #[cfg(all(feature = "metal", target_os = "macos"))]
                        Planner::Metal => case.placed.clone(),
                        #[cfg(any(feature = "wgpu-backend", feature = "cuda-driver"))]
                        #[allow(unreachable_patterns)]
                        // the arms present depend on the compiled drivers
                        _ => Vec::new(),
                    },
                };
                let old = match planner {
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    Planner::Metal => old_metal(&own, facts),
                    #[cfg(feature = "wgpu-backend")]
                    Planner::Wgsl => old_wgsl(&own, facts),
                    #[cfg(feature = "cuda-driver")]
                    Planner::Cuda => old_cuda(&own, facts),
                };
                let new = new_front(*planner, &own, facts);
                match (&old, &new) {
                    (Ok(old_ops), Ok(new_ops)) => {
                        assert_eq!(old_ops, new_ops, "{name} / {}: bound ops", own.label);
                    }
                    (Err(old_error), Err(new_error)) => {
                        assert_eq!(old_error, new_error, "{name} / {}: refusal", own.label);
                        refused += 1;
                    }
                    _ => panic!(
                        "{name} / {}: old {:?} vs new {:?}",
                        own.label,
                        old.as_ref().map(|_| "ok"),
                        new.as_ref().map(|_| "ok")
                    ),
                }
                compared += 1;
            }
        }
    }
    println!(
        "compared {compared} cases ({refused} refusals) over {} planners",
        planners.len()
    );
    println!("skipped: {skipped:?}");
    assert!(compared > 0, "no case compared anything");
}

#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "wgpu-backend"))]
mod inverted_entry {
    use proxima_tensor::{BoundOp, resolve_named_blocks};

    use super::*;
    #[cfg(feature = "cpu")]
    use crate::backend::{BackendError, execute_plan_named};
    use crate::backend::{
        Engine, GpuDriver, Plan, device_facts, lower_under, plan_named, plan_named_with_config,
    };
    use crate::config::RuntimeConfig;
    #[cfg(feature = "cpu")]
    use crate::cpu_step::cpu_step_binder;
    #[cfg(feature = "cpu")]
    use proxima_tensor::config::TensorExecutionConfig;
    #[cfg(feature = "cpu")]
    use proxima_tensor::cpu::{
        BufferPools, cpu_tensor_reserved_bytes, evaluate_quantized_named_with_config,
    };

    type Identity = (Vec<BoundOp>, Vec<String>);

    #[cfg(feature = "cpu")]
    fn cpu_execution(
        config: Option<&RuntimeConfig>,
        numeric: NumericPolicy,
    ) -> TensorExecutionConfig {
        match config {
            Some(value) => TensorExecutionConfig::builder()
                .numeric(value.numeric)
                .allow_fusion(value.allow_fusion)
                .exact_activations(value.exact_activations)
                .build(),
            None => TensorExecutionConfig::builder().numeric(numeric).build(),
        }
    }

    // the incumbent: the evaluator binding through the CPU binder with no plan and no memo, which
    // is what a CPU plan did before the entry lowered ahead of it
    #[cfg(feature = "cpu")]
    fn old_cpu_root(
        program: &[Op],
        named: &[(&str, QuantizedBlock<'_>)],
        execution: &TensorExecutionConfig,
    ) -> Result<Vec<u32>, String> {
        evaluate_quantized_named_with_config(
            program,
            &[],
            named,
            &[],
            (&mut BufferPools::default(), &mut None),
            None,
            execution,
            cpu_step_binder,
        )
        .map(|evaluated| {
            evaluated
                .root()
                .iter()
                .map(|value| value.to_bits())
                .collect()
        })
        .map_err(|error| error.to_string())
    }

    #[cfg(feature = "cpu")]
    fn compare_cpu(
        label: &str,
        program: &[Op],
        named: &[(&str, QuantizedBlock<'_>)],
        config: Option<&RuntimeConfig>,
        numeric: NumericPolicy,
    ) -> bool {
        let old = old_cpu_root(program, named, &cpu_execution(config, numeric));
        let planned = match config {
            Some(value) => {
                plan_named_with_config(value, program, &[], named, &[]).map(|(plan, _)| plan)
            }
            None => plan_named(Engine::Cpu, None, program, &[], named, &[], numeric),
        };
        let new = planned
            .and_then(|mut plan| execute_plan_named(&mut plan, named))
            .map(|evaluated| {
                evaluated
                    .root()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<u32>>()
            })
            .map_err(|error| error.to_string());
        match (old, new) {
            (Ok(old_bits), Ok(new_bits)) => {
                assert_eq!(old_bits, new_bits, "{label}: root bits");
                false
            }
            (Err(_), Err(_)) => true,
            (old, new) => panic!(
                "{label}: old {:?} vs new {:?}",
                old.map(|_| "ok"),
                new.map(|_| "ok")
            ),
        }
    }

    // the admission refusals the CPU plan kept when the lowering moved ahead of it
    #[cfg(feature = "cpu")]
    fn cpu_refusals(label: &str, program: &[Op], named: &[(&str, QuantizedBlock<'_>)]) -> usize {
        let mut refused = 0;
        for field in ["max_device_buffer_bytes", "max_single_device_buffer_bytes"] {
            let mut config = RuntimeConfig {
                engine: "cpu".into(),
                ..RuntimeConfig::default()
            };
            match field {
                "max_device_buffer_bytes" => config.constraints.max_device_buffer_bytes = Some(1),
                _ => config.constraints.max_single_device_buffer_bytes = Some(1),
            }
            assert!(
                matches!(
                    plan_named_with_config(&config, program, &[], named, &[]),
                    Err(BackendError::UnsupportedConstraint {
                        backend: "cpu",
                        field: refused_field,
                        reason: "cpu plans own no device buffers",
                    }) if refused_field == field
                ),
                "{label}: {field} must be refused by the CPU plan"
            );
            refused += 1;
        }
        let execution = cpu_execution(None, NumericPolicy::default());
        let Ok(shapes) = infer(program, &[]) else {
            return refused;
        };
        let Ok(reserved) = cpu_tensor_reserved_bytes(
            program,
            &shapes,
            named,
            &[],
            &[],
            &execution,
            cpu_step_binder,
        ) else {
            return refused;
        };
        let mut config = RuntimeConfig {
            engine: "cpu".into(),
            ..RuntimeConfig::default()
        };
        config.constraints.max_host_tensor_bytes = Some(reserved);
        assert!(
            plan_named_with_config(&config, program, &[], named, &[]).is_ok(),
            "{label}: the envelope exactly met admits the plan"
        );
        if reserved > 1 {
            config.constraints.max_host_tensor_bytes = Some(reserved - 1);
            assert!(
                matches!(
                    plan_named_with_config(&config, program, &[], named, &[]),
                    Err(BackendError::ResourceLimit {
                        backend: "cpu",
                        field: "max_host_tensor_bytes",
                        requested,
                        limit,
                    }) if requested == reserved && limit == reserved - 1
                ),
                "{label}: one byte under the envelope must be refused"
            );
            refused += 1;
        }
        refused
    }

    fn with_names(program: &[Op]) -> Vec<Op> {
        let mut count = 0;
        program
            .iter()
            .cloned()
            .map(|mut op| {
                if let Op::Input { name, .. } = &mut op {
                    *name = Some(format!("input_{count}"));
                    count += 1;
                }
                op
            })
            .collect()
    }

    fn configs() -> Vec<RuntimeConfig> {
        let fused = RuntimeConfig {
            allow_fusion: true,
            ..RuntimeConfig::default()
        };
        vec![RuntimeConfig::default(), fused]
    }

    // the sequence `plan_metal_blocks` ran in the entry's own arm, before the lowering moved above the match
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn old_metal(
        program: &[Op],
        named: &[(&str, QuantizedBlock<'_>)],
        config: Option<&RuntimeConfig>,
    ) -> Result<Identity, String> {
        use crate::metal::RebindContext;
        let policy = config.map_or(NumericPolicy::default(), |value| value.numeric);
        let blocks = resolve_named_blocks(program, named).map_err(|error| error.to_string())?;
        let facts = device_facts(GpuDriver::Metal, config).map_err(|error| error.to_string())?;
        let allow_fusion = config.is_none_or(|value| value.allow_fusion);
        let fuse_cached_attention = true;
        let (narrowed, lowered) = super::super::lower_for(
            program,
            &[],
            &blocks,
            &[],
            (policy, None),
            (allow_fusion, Some(fuse_cached_attention)),
            None,
            Some(&[]),
            &facts,
        )
        .map_err(|error| {
            crate::metal::refuse_unrenderable(error.into(), program, &blocks).to_string()
        })?;
        let (plan_policy, knobs, wavefront, diagnostics) = match config {
            Some(value) => (
                configured_policy(policy, value.dense_mma_input_layout, &facts),
                value.emit.clone(),
                value.wavefront_schedule,
                value.metal_diagnostics.clone(),
            ),
            None => (
                policy,
                crate::msl::ambient_knobs(),
                false,
                crate::metal_diagnostics::MetalDiagnostics::from_env(),
            ),
        };
        let plan = crate::metal::plan_lowered(
            (program, &narrowed),
            &[],
            lowered,
            plan_policy,
            knobs,
            RebindContext {
                numeric_policy: policy,
                fuse_cached_attention,
                allow_fusion,
                wavefront,
                placed_input_nodes: Vec::new(),
                diagnostics,
                facts,
                submission: crate::backend::Submission::default(),
                learned_shapes: None,
            },
        );
        let keys = plan.kernel_keys().map_err(|error| error.to_string())?;
        Ok((plan.resolved_ops().to_vec(), keys))
    }

    // the sequence `plan_wgpu_blocks` ran in the entry's own arm
    #[cfg(feature = "wgpu-backend")]
    fn old_wgsl(
        program: &[Op],
        named: &[(&str, QuantizedBlock<'_>)],
        config: Option<&RuntimeConfig>,
    ) -> Result<Identity, String> {
        let policy = config.map_or(NumericPolicy::default(), |value| value.numeric);
        let blocks = resolve_named_blocks(program, named).map_err(|error| error.to_string())?;
        let facts = device_facts(GpuDriver::Wgpu, config).map_err(|error| error.to_string())?;
        let (adapter, caps) =
            crate::wgpu_driver::probe_adapter().map_err(|error| error.to_string())?;
        let (narrowed, lowered) = super::super::lower_for(
            program,
            &[],
            &blocks,
            &[],
            (policy, config.map(|value| value.dense_mma_input_layout)),
            (config.is_none_or(|value| value.allow_fusion), None),
            None,
            Some(&[]),
            &facts,
        )
        .map_err(|error| error.to_string())?;
        let plan =
            crate::wgpu_driver::plan_lowered(&narrowed, &blocks, config, &adapter, caps, lowered)
                .map_err(|error| error.to_string())?;
        let keys = plan
            .kernel_identities()
            .map_err(|error| error.to_string())?;
        Ok((plan.resolved_ops().to_vec(), keys))
    }

    fn identity_of(plan: &Plan) -> Result<Identity, String> {
        match plan {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Plan::Metal(metal) => Ok((
                metal.resolved_ops().to_vec(),
                metal.kernel_keys().map_err(|error| error.to_string())?,
            )),
            #[cfg(feature = "wgpu-backend")]
            Plan::Wgpu(wgpu) => Ok((
                wgpu.resolved_ops().to_vec(),
                wgpu.kernel_identities()
                    .map_err(|error| error.to_string())?,
            )),
            #[allow(unreachable_patterns)] // the arms present depend on the compiled drivers
            _ => Err("no identity for this plan".to_owned()),
        }
    }

    fn old_entry(
        driver: GpuDriver,
        program: &[Op],
        named: &[(&str, QuantizedBlock<'_>)],
        config: Option<&RuntimeConfig>,
    ) -> Result<Identity, String> {
        match driver {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            GpuDriver::Metal => old_metal(program, named, config),
            #[cfg(feature = "wgpu-backend")]
            GpuDriver::Wgpu => old_wgsl(program, named, config),
            #[allow(unreachable_patterns)] // the arms present depend on the compiled drivers
            _ => Err("no old entry".to_owned()),
        }
    }

    fn compare(label: &str, old: Result<Identity, String>, new: Result<Identity, String>) -> bool {
        match (old, new) {
            (Ok(old_identity), Ok(new_identity)) => {
                assert_eq!(old_identity.0, new_identity.0, "{label}: resolved ops");
                assert_eq!(old_identity.1, new_identity.1, "{label}: kernel identities");
                false
            }
            (Err(_), Err(_)) => true,
            (old, new) => panic!(
                "{label}: old {:?} vs new {:?}",
                old.map(|_| "ok"),
                new.map(|_| "ok")
            ),
        }
    }

    #[test]
    fn the_inverted_entry_plans_exactly_as_the_old_entry_did() {
        let dtype = Codec::default()
            .to_dtype()
            .expect("the default format is a scalar");
        let mut drivers: Vec<(GpuDriver, &str)> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        drivers.push((GpuDriver::Metal, "metal"));
        #[cfg(feature = "wgpu-backend")]
        match crate::wgpu_driver::probe_adapter() {
            Ok(_) => drivers.push((GpuDriver::Wgpu, "wgpu")),
            Err(error) => skipped.push(format!("wgsl: no adapter ({error})")),
        }
        skipped.push("cuda, hip: no runtime opened on this host".into());
        let mut compared = 0usize;
        let mut refused = 0usize;
        for fixture in fixtures(dtype).expect("fixtures build") {
            let packed_two_level = fixture
                .packed
                .is_some_and(|codec| matches!(codec, Codec::Block(layout) if layout.sub.is_some()));
            if fixture.island || (fixture.packed.is_some() && !packed_two_level) {
                continue;
            }
            let program = with_names(&fixture.program);
            let shapes = infer(&program, &[]).expect("fixture infers");
            let inputs: Vec<Vec<_>> = program
                .iter()
                .enumerate()
                .filter(|(_, op)| matches!(op, Op::Input { .. }))
                .map(|(position, _)| {
                    vec![0.0; shapes.of(NodeId(position as u32)).iter().product::<u64>() as usize]
                })
                .collect();
            let packed_len = fixture
                .packed
                .zip(inputs.last())
                .and_then(|(codec, last)| codec.packed_len(last.len()))
                .unwrap_or(0);
            let packed = vec![0u8; packed_len];
            let blocks = blocks_with_packed_last(&inputs, fixture.packed, &packed);
            let names: Vec<String> = (0..blocks.len())
                .map(|index| format!("input_{index}"))
                .collect();
            let named: Vec<(&str, QuantizedBlock<'_>)> = names
                .iter()
                .map(String::as_str)
                .zip(blocks.iter().cloned())
                .collect();
            for (driver, label) in &drivers {
                let new_named = plan_named(
                    Engine::Gpu,
                    Some(*driver),
                    &program,
                    &[],
                    &named,
                    &[],
                    NumericPolicy::default(),
                )
                .map_err(|error| error.to_string())
                .and_then(|plan| identity_of(&plan));
                refused += usize::from(compare(
                    &format!("{label} named / {}", fixture.name),
                    old_entry(*driver, &program, &named, None),
                    new_named,
                ));
                compared += 1;
                for config in configs() {
                    let configured = RuntimeConfig {
                        gpu_driver: (*label).to_owned(),
                        engine: "gpu".into(),
                        ..config
                    };
                    let new_configured =
                        plan_named_with_config(&configured, &program, &[], &named, &[])
                            .map_err(|error| error.to_string())
                            .and_then(|(plan, _)| identity_of(&plan));
                    refused += usize::from(compare(
                        &format!(
                            "{label} configured fusion={} / {}",
                            configured.allow_fusion, fixture.name
                        ),
                        old_entry(*driver, &program, &named, Some(&configured)),
                        new_configured,
                    ));
                    compared += 1;
                }
            }
            #[cfg(feature = "cpu")]
            {
                let relaxed = NumericPolicy::bit_exact().with_flash_narrowing(true);
                for numeric in [NumericPolicy::default(), relaxed] {
                    refused += usize::from(compare_cpu(
                        &format!("cpu named {numeric:?} / {}", fixture.name),
                        &program,
                        &named,
                        None,
                        numeric,
                    ));
                    compared += 1;
                }
                for config in configs() {
                    let configured = RuntimeConfig {
                        engine: "cpu".into(),
                        ..config
                    };
                    refused += usize::from(compare_cpu(
                        &format!(
                            "cpu configured fusion={} / {}",
                            configured.allow_fusion, fixture.name
                        ),
                        &program,
                        &named,
                        Some(&configured),
                        NumericPolicy::default(),
                    ));
                    compared += 1;
                }
                let admission = cpu_refusals(&fixture.name, &program, &named);
                refused += admission;
                compared += admission;
            }
        }
        println!(
            "compared {compared} plans ({refused} refused by both) over {} drivers",
            drivers.len()
        );
        println!("skipped: {skipped:?}");
        assert!(compared > 0, "no plan compared anything");
    }

    fn rows_program(dtype: DType, body: ScalarOp) -> Vec<Op> {
        let mut program = Vec::new();
        let rows = proxima_tensor::spec::input_leaf(
            &mut program,
            dtype,
            vec![Extent::Symbolic(0)],
            "input_0",
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype,
                body,
                operands: vec![(
                    rows,
                    proxima_tensor::IndexMap::Affine(proxima_tensor::projection(1, &[0])),
                )],
                name: None,
            },
        );
        program
    }

    fn planned(
        driver: GpuDriver,
        config: Option<&RuntimeConfig>,
        program: &[Op],
        rows: u64,
    ) -> (Result<Identity, String>, u64) {
        let values = vec![1.0; rows as usize];
        let named = [("input_0", values.as_slice().into())];
        crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| match config {
            Some(configured) => plan_named_with_config(configured, program, &[rows], &named, &[])
                .map_err(|error| error.to_string())
                .and_then(|(plan, _)| identity_of(&plan)),
            None => plan_named(
                Engine::Gpu,
                Some(driver),
                program,
                &[rows],
                &named,
                &[],
                NumericPolicy::default(),
            )
            .map_err(|error| error.to_string())
            .and_then(|plan| identity_of(&plan)),
        })
    }

    #[test]
    fn a_second_plan_of_the_same_program_binds_nothing() {
        let dtype = Codec::default()
            .to_dtype()
            .expect("the default format is a scalar");
        let mut drivers: Vec<(GpuDriver, &str)> = Vec::new();
        println!("skipped: cuda, hip have no runtime opened on this host");
        #[cfg(all(feature = "metal", target_os = "macos"))]
        drivers.push((GpuDriver::Metal, "metal"));
        #[cfg(feature = "wgpu-backend")]
        match crate::wgpu_driver::probe_adapter() {
            Ok(_) => drivers.push((GpuDriver::Wgpu, "wgpu")),
            Err(error) => println!("skipped: wgsl has no adapter ({error})"),
        }
        let negate = rows_program(dtype, ScalarOp::Negate);
        let exponential = rows_program(dtype, ScalarOp::Exponential);
        let mut checked = 0usize;
        for (driver, label) in &drivers {
            let (first, first_binds) = planned(*driver, None, &negate, 2);
            let first = first.unwrap_or_else(|error| panic!("{label}: first plan: {error}"));
            assert_eq!(first_binds, 1, "{label}: the first plan lowers once");
            let (second, second_binds) = planned(*driver, None, &negate, 2);
            assert_eq!(second_binds, 0, "{label}: the second plan lowers nothing");
            assert_eq!(second.as_ref(), Ok(&first), "{label}: ops and identities");

            let configured = RuntimeConfig {
                gpu_driver: (*label).to_owned(),
                engine: "gpu".into(),
                ..RuntimeConfig::default()
            };
            let (first, _) = planned(*driver, Some(&configured), &negate, 2);
            let first = first.unwrap_or_else(|error| panic!("{label}: configured: {error}"));
            let (second, second_binds) = planned(*driver, Some(&configured), &negate, 2);
            assert_eq!(second_binds, 0, "{label}: the second configured plan");
            assert_eq!(
                second.as_ref(),
                Ok(&first),
                "{label}: configured identities"
            );

            let (_, other_program) = planned(*driver, None, &exponential, 2);
            assert_eq!(other_program, 1, "{label}: a different program lowers");
            let (_, other_symbols) = planned(*driver, None, &negate, 3);
            assert_eq!(other_symbols, 1, "{label}: different symbols lower");

            let values = [1.0; 5];
            let named = [("input_0", values.as_slice().into())];
            let blocks = resolve_named_blocks(&exponential, &named).expect("the block resolves");
            let device = device_facts(*driver, None).expect("the driver states its facts");
            let under = |facts: &Executes| {
                crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| {
                    lower_under(
                        facts,
                        None,
                        &exponential,
                        &[5],
                        &blocks,
                        &[],
                        (NumericPolicy::default(), false),
                        (None, &[]),
                    )
                    .map(|(_, lowered)| lowered.0.resolved)
                })
            };
            let (cold, cold_binds) = under(&device);
            let cold = cold.expect("the program lowers under the device facts");
            let (warm, warm_binds) = under(&device);
            let toggled = if device
                .forms
                .contains(proxima_tensor::Form::PartialScalarUnit)
            {
                device.without(proxima_tensor::Form::PartialScalarUnit)
            } else {
                device.with(proxima_tensor::Form::PartialScalarUnit)
            };
            let (other, base_binds) = under(&toggled);
            other.expect("the toggled facts lower the same program");
            assert_eq!((cold_binds, warm_binds), (1, 0), "{label}: same facts");
            assert_eq!(warm.expect("the cached lowering").len(), cold.len());
            assert_eq!(base_binds, 1, "{label}: different facts lower");
            checked += 1;
        }
        println!("checked the cache over {checked} drivers");
        #[cfg(all(feature = "metal", target_os = "macos"))]
        assert!(checked > 0, "no driver checked the cache");
    }
}
