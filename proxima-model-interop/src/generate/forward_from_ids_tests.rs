// workspace denies expect_used; a failed fixture must abort the test with its message
#![allow(clippy::expect_used)]

use alloc::vec::Vec;
use core::ops::ControlFlow;

use proxima_numeric::{DType, Numerics, NumericFormat};
use proxima_tensor::LoopCdMode;
use proxima_tokenizer::Vocab;

use super::{BackendRuntime, LoadedModel, LogitsSink, NodeValuesSink};
use crate::bind::ModelHparams;
use crate::error::InteropError;
use crate::recurrent_config::RecurrentConfig;
use crate::serving::ServingConfig;

fn byte_vocab() -> Vocab {
    let tokens: Vec<String> = (0..=255u8).map(|byte| format!("<0x{byte:02X}>")).collect();
    Vocab::new(tokens, &[], None, None, None).expect("a byte-level vocabulary builds")
}

const TINY_HEAD_DIM: u32 = 2;
// the smallest head width the decode split serves
const KERNEL_HEAD_DIM: u32 = 16;

fn dense_architecture() -> ModelHparams {
    dense_architecture_with_head_dim(TINY_HEAD_DIM)
}

fn dense_architecture_with_head_dim(head_dim: u32) -> ModelHparams {
    ModelHparams {
        vocab: 2,
        embedding: head_dim,
        feed_forward: 2,
        expert_feed_forward: 2,
        query_heads: 1,
        kv_heads: 1,
        kv_heads_by_layer: vec![1],
        head_dim,
        block_count: 1,
        expert_count: 0,
        expert_used_count: 0,
        rope_freq_base: 10_000.0,
        rms_epsilon: 1.0e-5,
        tied_embeddings: false,
        family: "llama".into(),
        sliding_rope: None,
    }
}

/// The fixture with every tensor stored as `dtype`; the values are small
/// integers, exact in any float format of two bytes or more.
fn dense_safetensors_as(dtype: DType) -> Vec<u8> {
    dense_safetensors_with_head_dim(dtype, TINY_HEAD_DIM)
}

/// The model's embedding equals its head width (one query head), so every
/// matrix keeps the two-wide reference values in its leading rows and
/// columns and zeroes the rest; any head width computes the reference logits.
fn dense_safetensors_with_head_dim(dtype: DType, head_dim: u32) -> Vec<u8> {
    let format = dtype.format().expect("a numeric dtype has a format");
    let width = head_dim as usize;
    let square = width * width;
    let identity = padded_rows(&[&[1.0, 0.0], &[0.0, 1.0]], width);
    let tensors = [
        (
            "model.embed_tokens.weight",
            padded_rows(&[&[3.0f32, 4.0], &[0.0, 5.0]], width),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            padded(&[1.0, 1.0], width),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            padded(&[1.0, 1.0], width),
        ),
        ("model.layers.0.self_attn.q_proj.weight", vec![0.0; square]),
        (
            "model.layers.0.self_attn.k_proj.weight",
            padded(&identity, square),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            padded(&identity, square),
        ),
        ("model.layers.0.self_attn.o_proj.weight", vec![0.0; square]),
        ("model.layers.0.mlp.gate_proj.weight", vec![0.0; 2 * width]),
        ("model.layers.0.mlp.up_proj.weight", vec![0.0; 2 * width]),
        ("model.layers.0.mlp.down_proj.weight", vec![0.0; 2 * width]),
        ("model.norm.weight", padded(&[1.0, 1.0], width)),
        ("lm_head.weight", identity),
    ];
    let encoded: Vec<(&str, usize, Vec<u8>)> = tensors
        .iter()
        .map(|(name, values)| {
            let width = values.len();
            let bytes = values
                .iter()
                .flat_map(|value| {
                    let mut element = vec![0u8; dtype.size_bytes()];
                    proxima_numeric::encode_scalar(*value, &format, &mut element)
                        .expect("the fixture value encodes in its dtype");
                    element
                })
                .collect();
            (*name, width, bytes)
        })
        .collect();
    let payloads = encoded
        .iter()
        .map(|(name, width, bytes)| proxima_safetensors::TensorPayload {
            name: (*name).into(),
            dtype,
            shape: vec![*width as u64],
            data: bytes,
        })
        .collect();
    proxima_safetensors::write_complete(&proxima_safetensors::SafetensorsModel {
        tensors: payloads,
        metadata: Default::default(),
    })
    .expect("write the tiny dense safetensors fixture")
}

fn padded<Value: Copy + Default>(prefix: &[Value], width: usize) -> Vec<Value> {
    let mut values = prefix.to_vec();
    values.resize(width, Value::default());
    values
}

fn padded_rows<Value: Copy + Default>(rows: &[&[Value]], columns: usize) -> Vec<Value> {
    rows.iter().flat_map(|row| padded(row, columns)).collect()
}

fn with_dense_model<Output>(run: impl FnOnce(&LoadedModel<'_>) -> Output) -> Output {
    with_dense_model_of_head_dim(TINY_HEAD_DIM, run)
}

fn with_dense_model_of_head_dim<Output>(
    head_dim: u32,
    run: impl FnOnce(&LoadedModel<'_>) -> Output,
) -> Output {
    let bytes = dense_safetensors_with_head_dim(
        Numerics::default()
            .weights
            .to_dtype()
            .expect("the reference weight format is a scalar"),
        head_dim,
    );
    let manifest = proxima_safetensors::parse_complete(&bytes).expect("parse the fixture");
    let header_length = u64::from_le_bytes(bytes[..8].try_into().expect("eight header bytes"));
    let model = LoadedModel::load_from_safetensors(
        &manifest,
        &bytes,
        header_length + 8,
        dense_architecture_with_head_dim(head_dim),
        byte_vocab(),
    )
    .expect("load the tiny dense model");
    run(&model)
}

fn guided(iterations: Option<u32>, mode: LoopCdMode, strength: f32) -> RecurrentConfig {
    RecurrentConfig {
        iterations,
        mode,
        strength,
        reference_iteration: 1,
    }
}

#[test]
fn an_ordinary_model_forwards_the_ids_it_is_given() {
    with_dense_model(|model| {
        let rows = model
            .forward_node_values_from_ids(
                &[0, 1],
                &[model.logits_root()],
                &ServingConfig::default(),
            )
            .expect("an ordinary model admits the default policy");

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].len(), 2, "one vocabulary row for the last position");
        assert!(model.recurrent_readout_roots().is_none());
        assert!(model.recurrent_config().is_neutral());
    });
}

#[test]
fn an_ordinary_model_refuses_any_recurrence_before_evaluating() {
    with_dense_model(|model| {
        for requested in [
            guided(Some(2), LoopCdMode::Disabled, 0.0),
            guided(None, LoopCdMode::FixedLogits, 0.5),
            guided(None, LoopCdMode::Disabled, 0.25),
        ] {
            let config = ServingConfig::default().with_recurrent(requested);

            let forward = model.forward_node_values_from_ids(&[0], &[model.logits_root()], &config);
            let generated = model.generate_from_ids(&[0], 1, &config, &mut |_| {
                core::ops::ControlFlow::Continue(())
            });

            assert!(
                matches!(
                    forward,
                    Err(InteropError::UnsupportedRecurrentConfig { .. })
                ),
                "{requested:?}: {forward:?}"
            );
            assert!(
                matches!(
                    generated,
                    Err(InteropError::UnsupportedRecurrentConfig { .. })
                ),
                "{requested:?}: {generated:?}"
            );
        }
    });
}

#[test]
fn a_forward_needs_tokens_the_vocabulary_has() {
    with_dense_model(|model| {
        let config = ServingConfig::default();
        let nodes = [model.logits_root()];

        let empty = model.forward_node_values_from_ids(&[], &nodes, &config);
        let outside = model.forward_node_values_from_ids(&[0, 7], &nodes, &config);

        assert!(
            matches!(empty, Err(InteropError::EmptyForwardTokens)),
            "{empty:?}"
        );
        assert!(
            matches!(
                outside,
                Err(InteropError::InvalidForwardToken {
                    position: 1,
                    token: 7,
                    vocab: 2
                })
            ),
            "{outside:?}"
        );
    });
}

#[test]
fn teacher_forced_rows_equal_a_full_forward_over_each_forced_prefix() {
    with_dense_model_of_head_dim(KERNEL_HEAD_DIM, |model| {
        let config = ServingConfig::default();
        let prompt = [0u32, 1];
        let forced = [1u32, 0, 1];

        let rows = model
            .teacher_forced_logits_from_ids(&prompt, &forced, &config)
            .expect("the tiny model teacher-forces three tokens");

        assert_eq!(rows.len(), forced.len(), "one row per forced token");
        for (step, row) in rows.iter().enumerate() {
            let prefix: Vec<u32> = prompt.iter().chain(&forced[..step]).copied().collect();
            let expected = model
                .forward_node_values_from_ids(&prefix, &[model.logits_root()], &config)
                .expect("a full forward over the prefix")
                .remove(0);
            assert_eq!(row.len(), expected.len(), "step {step} row width");
            for (got, want) in row.iter().zip(&expected) {
                assert!((got - want).abs() < 1.0e-5, "step {step}: {got} vs {want}");
            }
        }
    });
}

#[test]
fn teacher_forcing_refuses_recurrence_an_ordinary_model_cannot_run() {
    with_dense_model(|model| {
        let config =
            ServingConfig::default().with_recurrent(guided(Some(2), LoopCdMode::Disabled, 0.0));

        let rows = model.teacher_forced_logits_from_ids(&[0], &[1], &config);

        assert!(
            matches!(rows, Err(InteropError::UnsupportedRecurrentConfig { .. })),
            "{rows:?}"
        );
    });
}

#[test]
fn an_empty_prompt_is_refused_before_any_prefill() {
    with_dense_model(|model| {
        let config = ServingConfig::default();
        let mut runtime = BackendRuntime::new(&config);

        let outcome = model.run_decode_loop_observed_seeded(
            "",
            4,
            &config,
            &mut runtime,
            None,
            &mut LogitsSink::Discard,
            &mut NodeValuesSink::Discard,
            &mut |_event| ControlFlow::Continue(()),
            None,
            false,
            None,
            None,
        );

        assert!(
            matches!(outcome, Err(InteropError::EmptyForwardTokens)),
            "an empty prompt must be refused with EmptyForwardTokens, got {:?}",
            outcome.as_ref().map(|_| ())
        );
    });
}

#[cfg(not(feature = "gpu"))]
#[test]
fn a_cpu_decode_binds_once_per_width_class_while_the_kv_length_grows() {
    with_dense_model(|model| {
        let config = ServingConfig::default();
        let mut runtime = BackendRuntime::new(&config);

        let (ids, _text, _stopped) = model
            .run_decode_loop("\u{0}\u{1}", 6, &config, &mut runtime)
            .expect("the tiny model decodes six tokens");

        assert!(
            ids.len() >= 3,
            "control: the decode must take more forward steps than there are width classes, got {} tokens",
            ids.len()
        );
        assert_eq!(
            runtime.cpu_plan_binds(),
            2,
            "one bind for the prompt width and one for the decode width across {} tokens",
            ids.len()
        );
    });
}

/// A half-width checkpoint binds its embedding table and its Q/K projections
/// as views of the file instead of widening them, and the forward must still
/// read exactly the values the reference-width file holds.
#[test]
fn a_half_width_checkpoint_forwards_the_logits_of_the_reference_width_one() {
    let logits_of = |model: &LoadedModel<'_>| {
        model
            .forward_node_values_from_ids(&[0, 1], &[model.logits_root()], &ServingConfig::default())
            .expect("the tiny model forwards")
            .remove(0)
    };
    let reference = with_dense_model(logits_of);
    let half_width: Vec<DType> = NumericFormat::ALL
        .iter()
        .filter_map(NumericFormat::to_dtype)
        .filter(|dtype| dtype.is_float() && dtype.size_bytes() == 2)
        .collect();
    assert!(
        !half_width.is_empty(),
        "the numeric registry names narrow activation formats"
    );
    for dtype in half_width {
        let bytes = dense_safetensors_as(dtype);
        let manifest = proxima_safetensors::parse_complete(&bytes).expect("parse the fixture");
        let header_length = u64::from_le_bytes(bytes[..8].try_into().expect("eight header bytes"));
        let model = LoadedModel::load_from_safetensors(
            &manifest,
            &bytes,
            header_length + 8,
            dense_architecture(),
            byte_vocab(),
        )
        .expect("load the narrow-format model");
        assert_eq!(logits_of(&model), reference, "{dtype:?} logits");
    }
}
