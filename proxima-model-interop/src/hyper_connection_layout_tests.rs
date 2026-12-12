use proxima_numeric::Numerics;
use proxima_tensor::spec::{
    append_hyper_connection_combine, append_hyper_connection_mix, count_constant, input_leaf,
    scalar_constant, symbolic_leaf,
};
use proxima_tensor::{Extent, Op};

use crate::test_support::{hyper_connection_gguf_path, parsed_gguf_header};

const STREAMS: u32 = 4;
const EMBEDDING: u32 = 2048;
const RANK: u32 = 256;

/// `(checkpoint tensor, extents the builders declare, ggml dims the real
/// header states, ne0 first)`. The three norm tensors are stored as ONE flat
/// axis of `streams*embedding`, so their header row is checked element-count
/// equal to the declared `[embedding, streams]` rather than axis equal.
const REAL_HEADER: [(&str, &[u32], &[u64]); 9] = [
    ("blk.0.hc_attn_norm.weight", &[EMBEDDING, STREAMS], &[8192]),
    (
        "blk.0.hc_attn_down_inject.weight",
        &[STREAMS * EMBEDDING, RANK + STREAMS],
        &[8192, 260],
    ),
    (
        "blk.0.hc_attn_up.weight",
        &[RANK, STREAMS * EMBEDDING],
        &[256, 8192],
    ),
    ("blk.0.hc_ffn_norm.weight", &[EMBEDDING, STREAMS], &[8192]),
    (
        "blk.0.hc_ffn_down_inject.weight",
        &[STREAMS * EMBEDDING, RANK + STREAMS],
        &[8192, 260],
    ),
    (
        "blk.0.hc_ffn_up.weight",
        &[RANK, STREAMS * EMBEDDING],
        &[256, 8192],
    ),
    ("output_hc_norm.weight", &[EMBEDDING, STREAMS], &[8192]),
    (
        "output_hc_down.weight",
        &[STREAMS * EMBEDDING, RANK],
        &[8192, 256],
    ),
    (
        "output_hc_up.weight",
        &[RANK, STREAMS * EMBEDDING],
        &[256, 8192],
    ),
];

/// One layer module and the final head module, built from the two
/// hyper-connection builders alone, every weight leaf declared at
/// [`REAL_HEADER`]'s extents. Lowering it proves those extents are the ones
/// the builders consume, not a table written beside them.
fn one_layer_program() -> Vec<Op> {
    let dtype = Numerics::default()
        .activation
        .to_dtype()
        .unwrap_or_else(|| panic!("the reference activation is a scalar format"));
    let streams = STREAMS;
    let embedding = EMBEDDING;
    let rank = RANK;
    let mut program = Vec::new();
    let activation = |program: &mut Vec<Op>, axes: &[u32]| {
        let mut shape = alloc::vec![Extent::Symbolic(0)];
        shape.extend(axes.iter().map(|extent| Extent::Static(*extent)));
        input_leaf(program, dtype, shape, "activation")
    };
    let x = activation(&mut program, &[streams, embedding]);
    let residual = activation(&mut program, &[streams, embedding]);
    let block_out = activation(&mut program, &[embedding]);
    let eps = symbolic_leaf(&mut program, dtype, "eps");
    let inv_dim = count_constant(&mut program, embedding);
    let inv_hc = scalar_constant(
        &mut program,
        1.0 / streams as proxima_tensor::op::ConstantLiteral,
    );
    let one = scalar_constant(&mut program, 1.0);
    let two = scalar_constant(&mut program, 2.0);

    for (norm, down_inject, up, inject_rows) in [
        (
            "blk.0.hc_attn_norm.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_attn_up.weight",
            streams,
        ),
        (
            "blk.0.hc_ffn_norm.weight",
            "blk.0.hc_ffn_down_inject.weight",
            "blk.0.hc_ffn_up.weight",
            streams,
        ),
        (
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            0,
        ),
    ] {
        let w_norm = input_leaf(
            &mut program,
            dtype,
            alloc::vec![Extent::Static(embedding), Extent::Static(streams)],
            norm,
        );
        let w_down_inject = input_leaf(
            &mut program,
            dtype,
            alloc::vec![
                Extent::Static(streams * embedding),
                Extent::Static(rank + inject_rows)
            ],
            down_inject,
        );
        let w_up = input_leaf(
            &mut program,
            dtype,
            alloc::vec![Extent::Static(rank), Extent::Static(streams * embedding)],
            up,
        );
        let (_, inject) = append_hyper_connection_mix(
            &mut program,
            x,
            inv_dim,
            eps,
            inv_hc,
            one,
            w_norm,
            w_down_inject,
            w_up,
            streams,
            embedding,
            rank,
            inject_rows,
            dtype,
        )
        .unwrap_or_else(|error| {
            panic!("the mix lowers at the real checkpoint's extents: {error:?}")
        });
        match (inject, inject_rows) {
            (Some(inject), _) => {
                append_hyper_connection_combine(
                    &mut program,
                    residual,
                    block_out,
                    inject,
                    inv_hc,
                    one,
                    two,
                    dtype,
                )
                .unwrap_or_else(|error| panic!("the combine lowers: {error:?}"));
            }
            (None, 0) => {}
            (None, _) => panic!("a layer mix must carry inject rows"),
        }
    }
    program
}

#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF"]
fn hyper_connection_real_header_has_no_leaf_shape_mismatch() {
    let parsed = parsed_gguf_header(&hyper_connection_gguf_path());
    let program = one_layer_program();
    assert!(
        !program.is_empty(),
        "the two builders lower a one-layer program"
    );
    for (name, declared, header) in REAL_HEADER {
        let tensor = parsed
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("the real header must carry {name}"));
        assert_eq!(
            tensor.dims.as_slice(),
            header,
            "{name}: the real header's ggml dims"
        );
        let declared_elements: u64 = declared.iter().map(|extent| u64::from(*extent)).product();
        assert_eq!(
            tensor.element_count(),
            declared_elements,
            "{name}: header {header:?} and declared {declared:?} disagree on element count (LeafShapeMismatch)"
        );
    }
}
