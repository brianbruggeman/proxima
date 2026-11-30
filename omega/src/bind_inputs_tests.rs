use alloc::borrow::Cow;

use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::bind::{LeafFormats, narrow_accumulations};
use proxima_tensor::spec::{elementwise, non_causal_attention_halves, reduce_like};
use proxima_tensor::test_support::widened_sum_of_squares;
use proxima_tensor::{
    Executes, Extent, NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp, TensorError, append, infer,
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
        plain("widened island", widened_sum_of_squares(4, 16).program, true),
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
