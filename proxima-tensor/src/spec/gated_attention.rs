use super::*;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
pub(super) mod hyper_connection_tests {
    use super::*;
    use proxima_numeric::Numerics;

    /// Deterministic xorshift64, not a real RNG -- reproducible "random"
    /// f32 inputs without a `rand` dependency in this crate's test code.
    fn next_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (((*state >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5) * 2.0
    }

    fn filled(state: &mut u64, len: usize) -> Vec<f32> {
        (0..len).map(|_| next_f32(state)).collect()
    }

    /// The binder's own transpose (`transpose_out_in_to_in_out`,
    /// `proxima-model-interop/src/bind.rs:2637`): a `[rows, columns]` tensor
    /// stored ggml-order (`row + rows*column`) becomes the program's
    /// row-major `[rows, columns]` buffer (`row*columns + column`).
    fn transposed<T: Copy + Default>(data: &[T], rows: usize, columns: usize) -> Vec<T> {
        let mut out = alloc::vec![T::default(); data.len()];
        for row in 0..rows {
            for column in 0..columns {
                out[row * columns + column] = data[row + rows * column];
            }
        }
        out
    }

    fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu_f64(x: f64) -> f64 {
        x * sigmoid_f64(x)
    }

    /// f64 loop from PR 27742 line 2705-2751's own equations, independent
    /// of every builder above -- the oracle
    /// [`append_hyper_connection_mix`]'s test compares against. Each weight
    /// is flat in the file's ggml order: element `(k, n)` of a `[K, N]`
    /// tensor sits at `k + K*n`.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_reference(
        tokens: usize,
        hc: usize,
        embedding: usize,
        low_rank: usize,
        inject_rows: usize,
        x: &[f32],
        w_norm: &[f32],
        w_down_inject: &[f32],
        w_up: &[f32],
        eps: f64,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let at_x = |s: usize, h: usize, i: usize| f64::from(x[(s * hc + h) * embedding + i]);
        let at_w_norm = |h: usize, i: usize| f64::from(w_norm[i + embedding * h]);
        let at_w_down = |h: usize, i: usize, n: usize| {
            f64::from(w_down_inject[(h * embedding + i) + hc * embedding * n])
        };
        let at_w_up =
            |r: usize, h: usize, i: usize| f64::from(w_up[r + low_rank * (h * embedding + i)]);

        let mut xn = alloc::vec![0.0f64; tokens * hc * embedding];
        for s in 0..tokens {
            for h in 0..hc {
                let sum_sq: f64 = (0..embedding).map(|i| at_x(s, h, i).powi(2)).sum();
                let inv_rms = 1.0 / ((sum_sq / embedding as f64) + eps).sqrt();
                for i in 0..embedding {
                    xn[(s * hc + h) * embedding + i] = at_x(s, h, i) * inv_rms * at_w_norm(h, i);
                }
            }
        }
        let at_xn = |s: usize, h: usize, i: usize| xn[(s * hc + h) * embedding + i];

        let mut mixed = alloc::vec![0.0f64; tokens * embedding];
        for s in 0..tokens {
            let lo: Vec<f64> = (0..low_rank)
                .map(|r| {
                    let raw: f64 = (0..hc)
                        .flat_map(|h| (0..embedding).map(move |i| (h, i)))
                        .map(|(h, i)| at_xn(s, h, i) * at_w_down(h, i, r))
                        .sum();
                    silu_f64(raw / hc as f64)
                })
                .collect();
            for h in 0..hc {
                for i in 0..embedding {
                    let up: f64 = (0..low_rank).map(|r| lo[r] * at_w_up(r, h, i)).sum();
                    mixed[s * embedding + i] += at_xn(s, h, i) * sigmoid_f64(up);
                }
            }
            for i in 0..embedding {
                mixed[s * embedding + i] /= hc as f64;
            }
        }

        let inject = (inject_rows > 0).then(|| {
            let mut inject = alloc::vec![0.0; tokens * inject_rows];
            for s in 0..tokens {
                for o in 0..inject_rows {
                    inject[s * inject_rows + o] = (0..hc)
                        .flat_map(|h| (0..embedding).map(move |i| (h, i)))
                        .map(|(h, i)| at_xn(s, h, i) * at_w_down(h, i, low_rank + o))
                        .sum();
                }
            }
            inject
        });

        (mixed, inject)
    }

    fn hc_combine_reference(
        tokens: usize,
        hc: usize,
        embedding: usize,
        residual: &[f32],
        block_out: &[f32],
        inject: &[f64],
    ) -> Vec<f64> {
        let mut result = alloc::vec![0.0f64; tokens * hc * embedding];
        for s in 0..tokens {
            for h in 0..hc {
                let weight = 2.0 * sigmoid_f64(inject[s * hc + h] / hc as f64);
                for i in 0..embedding {
                    let residual_value = f64::from(residual[(s * hc + h) * embedding + i]);
                    let block_out_value = f64::from(block_out[s * embedding + i]);
                    result[(s * hc + h) * embedding + i] =
                        residual_value + block_out_value * weight;
                }
            }
        }
        result
    }

    /// A mix's outputs beside the reference's: mixed, then inject.
    type MixOutputs = (Vec<f32>, Vec<f64>, Option<Vec<f32>>, Option<Vec<f64>>);

    /// The largest absolute difference between a program output and the
    /// reference, and how many elements exceed `tolerance`.
    fn max_abs_and_beyond<Actual, Expected>(
        actual: &[Actual],
        expected: &[Expected],
        tolerance: Expected,
    ) -> (Expected, usize)
    where
        Actual: Copy + Into<Expected>,
        Expected: Copy + Default + PartialOrd + core::ops::Sub<Output = Expected>,
    {
        actual.iter().zip(expected).fold(
            (Expected::default(), 0),
            |(max_abs, beyond), (actual, expected)| {
                let difference = (*actual).into() - *expected;
                let magnitude = if difference < Expected::default() {
                    Expected::default() - difference
                } else {
                    difference
                };
                let beyond = if magnitude > tolerance {
                    beyond + 1
                } else {
                    beyond
                };
                (
                    if magnitude > max_abs {
                        magnitude
                    } else {
                        max_abs
                    },
                    beyond,
                )
            },
        )
    }

    /// Exchanges the lo and inject column blocks of the fused down weight's
    /// flat ggml-order storage, element `(row, column)` at `row + rows*column`.
    /// The blocks differ in width when `rank != inject_rows`, so only their
    /// shared prefix swaps.
    fn swap_inject_block<Value>(data: &mut [Value], rows: usize, rank: usize, inject_rows: usize) {
        for row in 0..rows {
            for offset in 0..rank.min(inject_rows) {
                data.swap(row + rows * offset, row + rows * (rank + offset));
            }
        }
    }

    /// Builds a program exercising just [`append_hyper_connection_mix`] at
    /// `(tokens, hc, embedding, low_rank)`, evaluates it on random inputs,
    /// and asserts every output element matches [`hc_mix_reference`]'s
    /// independent f64 loop within `1e-5`. Returns whether the builder
    /// produced an inject block.
    fn assert_mix_matches_reference(
        tokens: usize,
        hc: usize,
        embedding: usize,
        low_rank: usize,
        with_inject: bool,
        seed: u64,
    ) -> bool {
        let inject_rows = if with_inject { hc } else { 0 };
        let (mixed, expected_mixed, inject, expected_inject) =
            mix_against_reference(tokens, hc, embedding, low_rank, inject_rows, false, seed);
        let (max_abs_mixed, beyond_mixed) = max_abs_and_beyond(&mixed, &expected_mixed, 1e-5);
        assert_eq!(
            beyond_mixed, 0,
            "mixed count beyond tolerance, max abs difference {max_abs_mixed}"
        );
        let inject_present = inject.is_some();
        match (inject, expected_inject) {
            (Some(inject), Some(expected_inject)) => {
                let (max_abs_inject, beyond_inject) =
                    max_abs_and_beyond(&inject, &expected_inject, 1e-5);
                assert_eq!(
                    beyond_inject, 0,
                    "inject count beyond tolerance, max abs difference {max_abs_inject}"
                );
            }
            (None, None) => {}
            _ => panic!("builder and reference must agree on whether inject is present"),
        }
        inject_present
    }

    /// [`assert_mix_matches_reference`]'s program, evaluated: the mix at
    /// `(tokens, hc, embedding, low_rank, inject_rows)` on seeded inputs,
    /// beside [`hc_mix_reference`]'s independent f64 loop. Each weight is
    /// the file's flat ggml order transposed into the program's row-major
    /// `[K, N]` buffer (the binder's own copy); `swap_inject` exchanges the lo
    /// and inject column blocks of the fused down weight in the program only,
    /// so the reference still computes the formula on the true weight.
    fn mix_against_reference(
        tokens: usize,
        hc: usize,
        embedding: usize,
        low_rank: usize,
        inject_rows: usize,
        swap_inject: bool,
        seed: u64,
    ) -> MixOutputs {
        let dtype = Numerics::default()
            .activation
            .to_dtype()
            .expect("the reference activation is a scalar format");
        let mut state = seed;
        let x_data = filled(&mut state, tokens * hc * embedding);
        let w_norm_data = filled(&mut state, embedding * hc);
        let w_down_inject_data = filled(&mut state, hc * embedding * (low_rank + inject_rows));
        let w_up_data = filled(&mut state, low_rank * hc * embedding);
        let eps_data = alloc::vec![1e-6; tokens];
        let mut w_down_program_source = w_down_inject_data.clone();
        if swap_inject {
            swap_inject_block(
                &mut w_down_program_source,
                hc * embedding,
                low_rank,
                inject_rows,
            );
        }

        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            dtype,
            alloc::vec![
                Extent::Symbolic(0),
                Extent::Static(hc as u32),
                Extent::Static(embedding as u32)
            ],
            "x",
        );
        let w_norm = input_leaf(
            &mut program,
            dtype,
            alloc::vec![Extent::Static(embedding as u32), Extent::Static(hc as u32)],
            "w_norm",
        );
        let w_down_inject = input_leaf(
            &mut program,
            dtype,
            alloc::vec![
                Extent::Static((hc * embedding) as u32),
                Extent::Static((low_rank + inject_rows) as u32)
            ],
            "w_down_inject",
        );
        let w_up = input_leaf(
            &mut program,
            dtype,
            alloc::vec![
                Extent::Static(low_rank as u32),
                Extent::Static((hc * embedding) as u32)
            ],
            "w_up",
        );
        let inv_dim = count_constant(&mut program, embedding as u32);
        let eps = symbolic_leaf(&mut program, dtype, "eps");
        let hc_scalar = scalar_constant(&mut program, hc as _);
        let inv_hc = elementwise(
            &mut program,
            dtype,
            ScalarOp::Reciprocal,
            &[(hc_scalar, "->")],
        )
        .expect("hc reciprocal lowers");
        let one = scalar_constant(&mut program, 1.0);

        let (mixed, inject) = append_hyper_connection_mix(
            &mut program,
            x,
            inv_dim,
            eps,
            inv_hc,
            one,
            w_norm,
            w_down_inject,
            w_up,
            hc as u32,
            embedding as u32,
            low_rank as u32,
            inject_rows as u32,
            dtype,
        )
        .expect("hyper-connection mix lowers");

        let w_norm_program = transposed(&w_norm_data, embedding, hc);
        let w_down_program = transposed(
            &w_down_program_source,
            hc * embedding,
            low_rank + inject_rows,
        );
        let w_up_program = transposed(&w_up_data, low_rank, hc * embedding);
        let named = alloc::vec![
            ("x", x_data.as_slice()),
            ("w_norm", w_norm_program.as_slice()),
            ("w_down_inject", w_down_program.as_slice()),
            ("w_up", w_up_program.as_slice()),
            ("eps", eps_data.as_slice()),
        ];
        let mut outputs = alloc::vec![mixed];
        if let Some(inject) = inject {
            outputs.push(inject);
        }

        let evaluated = crate::cpu::evaluate_named(&program, &[tokens as u64], &named, &outputs)
            .expect("hyper-connection mix evaluates");

        let (mixed_values, _) = evaluated.get(mixed).expect("mixed output present");
        let (expected_mixed, expected_inject) = hc_mix_reference(
            tokens,
            hc,
            embedding,
            low_rank,
            inject_rows,
            &x_data,
            &w_norm_data,
            &w_down_inject_data,
            &w_up_data,
            1e-6,
        );
        let inject_values = inject.map(|inject| {
            evaluated
                .get(inject)
                .expect("inject output present")
                .0
                .to_vec()
        });
        (
            mixed_values.to_vec(),
            expected_mixed,
            inject_values,
            expected_inject,
        )
    }

    #[test]
    fn mix_matches_f64_reference_at_hc_2() {
        assert_mix_matches_reference(3, 2, 4, 3, true, 0x517c_c1b7_2722_0a95);
    }

    #[test]
    fn mix_matches_f64_reference_at_hc_4() {
        assert_mix_matches_reference(2, 4, 3, 2, true, 0x9e37_79b9_7f4a_7c15);
    }

    /// The final output mixer's own shape (reference: PR 27742 line
    /// 2860-2862): `w_inject = None`, no scatter weight computed.
    #[test]
    fn mix_matches_f64_reference_for_the_final_mixer_form() {
        assert_mix_matches_reference(2, 2, 3, 2, false, 0xd1b5_4a32_d192_ed03);
    }

    /// The combine program at `(tokens, hc, embedding)`, fed the builder's
    /// `inject` scatter weight and compared against
    /// [`hc_combine_reference`] fed `expected_inject`: the largest
    /// absolute difference and how many elements exceed
    /// [`HYPER_CONNECTION_TOLERANCE`].
    fn combine_against_reference(
        tokens: usize,
        hc: usize,
        embedding: usize,
        inject: &[f32],
        expected_inject: &[f64],
        seed: u64,
    ) -> (f64, usize) {
        let dtype = Numerics::default()
            .activation
            .to_dtype()
            .expect("the reference activation is a scalar format");
        let mut state = seed;
        let residual_data = filled(&mut state, tokens * hc * embedding);
        let block_out_data = filled(&mut state, tokens * embedding);
        let mut program = Vec::new();
        let residual = input_leaf(
            &mut program,
            dtype,
            alloc::vec![
                Extent::Symbolic(0),
                Extent::Static(hc as u32),
                Extent::Static(embedding as u32)
            ],
            "residual",
        );
        let block_out = input_leaf(
            &mut program,
            dtype,
            alloc::vec![Extent::Symbolic(0), Extent::Static(embedding as u32)],
            "block_out",
        );
        let inject_leaf = input_leaf(
            &mut program,
            dtype,
            alloc::vec![Extent::Symbolic(0), Extent::Static(hc as u32)],
            "inject",
        );
        let hc_scalar = scalar_constant(&mut program, hc as _);
        let inv_hc = elementwise(
            &mut program,
            dtype,
            ScalarOp::Reciprocal,
            &[(hc_scalar, "->")],
        )
        .expect("hc reciprocal lowers");
        let one = scalar_constant(&mut program, 1.0);
        let two = scalar_constant(&mut program, 2.0);
        let combined = append_hyper_connection_combine(
            &mut program,
            residual,
            block_out,
            inject_leaf,
            inv_hc,
            one,
            two,
            dtype,
        )
        .expect("hyper-connection combine lowers");
        let named: Vec<(&str, &[f32])> = alloc::vec![
            ("residual", residual_data.as_slice()),
            ("block_out", block_out_data.as_slice()),
            ("inject", inject),
        ];
        let evaluated = crate::cpu::evaluate_named(&program, &[tokens as u64], &named, &[combined])
            .expect("combine evaluates");
        let (combined_values, _) = evaluated.get(combined).expect("combined output present");
        let expected = hc_combine_reference(
            tokens,
            hc,
            embedding,
            &residual_data,
            &block_out_data,
            expected_inject,
        );
        max_abs_and_beyond(combined_values, &expected, 1e-5)
    }

    #[test]
    fn combine_matches_f64_reference() {
        let tokens = 3usize;
        let hc = 2usize;
        let embedding = 4usize;
        let mut state = 0xbf58_476d_1ce4_e5b9u64;
        let inject_data = filled(&mut state, tokens * hc);
        let inject_reference: Vec<_> = inject_data.iter().map(|value| (*value).into()).collect();
        let (max_abs_diff, beyond) = combine_against_reference(
            tokens,
            hc,
            embedding,
            &inject_data,
            &inject_reference,
            0xbf58_476d_1ce4_e5b9,
        );
        assert_eq!(
            beyond, 0,
            "combine count beyond tolerance, max abs difference {max_abs_diff}"
        );
    }

    #[test]
    fn a_fused_down_inject_mix_matches_the_incumbent_formula() {
        let (mixed, expected_mixed, inject, expected_inject) =
            mix_against_reference(2, 4, 8, 3, 4, false, 0x2545_f491_4f6c_dd1d);
        let (max_abs_mixed, beyond_mixed) = max_abs_and_beyond(&mixed, &expected_mixed, 1e-5);
        assert_eq!(
            beyond_mixed, 0,
            "mixed count beyond tolerance, max abs difference {max_abs_mixed}"
        );
        let inject = inject.expect("inject_rows 4 returns an inject block");
        let expected_inject =
            expected_inject.expect("the reference computes inject when inject_rows > 0");
        let (max_abs_inject, beyond_inject) = max_abs_and_beyond(&inject, &expected_inject, 1e-5);
        assert_eq!(
            beyond_inject, 0,
            "inject count beyond tolerance, max abs difference {max_abs_inject}"
        );
        let (max_abs_combined, beyond_combined) =
            combine_against_reference(2, 4, 8, &inject, &expected_inject, 0x2545_f491_4f6c_dd1d);
        assert_eq!(
            beyond_combined, 0,
            "combine count beyond tolerance, max abs difference {max_abs_combined}"
        );
        println!(
            "fused: mixed max abs {max_abs_mixed} beyond {beyond_mixed}, inject max abs {max_abs_inject} beyond {beyond_inject}, combine max abs {max_abs_combined} beyond {beyond_combined}"
        );
    }

    #[test]
    fn a_swapped_inject_slice_changes_the_mix() {
        let (mixed, expected_mixed, inject, expected_inject) =
            mix_against_reference(2, 4, 8, 3, 4, true, 0x2545_f491_4f6c_dd1d);
        let (max_abs_mixed, beyond_mixed) = max_abs_and_beyond(&mixed, &expected_mixed, 1e-5);
        assert!(
            beyond_mixed > 0,
            "a swapped inject slice must move the mix, max abs difference {max_abs_mixed}"
        );
        let (max_abs_inject, beyond_inject) = max_abs_and_beyond(
            &inject.expect("inject_rows 4 returns an inject block"),
            &expected_inject.expect("the reference computes inject when inject_rows > 0"),
            1e-5,
        );
        assert!(
            beyond_inject > 0,
            "a swapped inject slice must move the inject, max abs difference {max_abs_inject}"
        );
        println!(
            "swapped: mixed max abs {max_abs_mixed} beyond {beyond_mixed}, inject max abs {max_abs_inject} beyond {beyond_inject}"
        );
    }

    #[test]
    fn a_head_mix_has_no_inject() {
        let inject_present = assert_mix_matches_reference(2, 4, 8, 3, false, 0xd1b5_4a32_d192_ed03);
        assert!(!inject_present, "inject_rows 0 must return no inject");
    }

    /// The dot product of two same-format rows: the element type comes from
    /// the operands, so a reference needs no format of its own.
    fn dot<Value>(left: &[Value], right: &[Value]) -> Value
    where
        Value: Copy + core::iter::Sum + core::ops::Mul<Output = Value>,
    {
        left.iter()
            .zip(right)
            .map(|(left, right)| *left * *right)
            .sum()
    }

    /// The element count of a declared extent list with every symbol bound.
    fn leaf_len(shape: &[Extent], symbols: &[u64]) -> usize {
        shape
            .iter()
            .map(|extent| match extent {
                Extent::Static(value) => *value as usize,
                Extent::Symbolic(axis) => symbols[*axis as usize] as usize,
            })
            .product()
    }

    /// The routed hybrid with its streams on: 2 layers (recurrent then
    /// attention) at the tiny descriptor's extents, 2 streams at rank 3, every
    /// leaf seeded. Evaluated on the CPU, then walked by the compositional
    /// reference: the embedding broadcast, each layer's mix and combine around
    /// the CPU-evaluated mixer and MoE, the head mix and the output projection.
    /// Returns the head and logits comparisons as (max abs difference, count
    /// beyond tolerance), the difference formatted so the report can quote it.
    fn streamed_routed_case(swap_layer0_inject: bool) -> (String, usize, String, usize) {
        let tokens = 3usize;
        // symbol 0 is the token axis, symbol 1 the decode cache length
        let symbols = [tokens as u64, 1];
        let mut descriptor = crate::spec::tests::hybrid_routed_descriptor::descriptor(&[
            LayerKind::Gdn,
            LayerKind::Attention,
        ]);
        let connection = HyperConnection {
            streams: 2,
            rank: 3,
        };
        descriptor.hyper_connection = Some(connection);
        let streams = connection.streams;
        let rank = connection.rank;
        let embedding = descriptor.embedding as usize;
        let vocab = descriptor.vocab as usize;
        let lowered = build_forward(&descriptor).expect("the streamed routed hybrid lowers");
        let hidden = lowered.hidden.expect("the head mix is the hidden root");
        let logits = lowered.logits;

        // Projection matrices transpose for the program. Norms already have contiguous embedding lanes.
        let mut state = 0x9e37_79b9_7f4a_7c15;
        let mut named = Vec::new();
        let mut reference_weights = Vec::new();
        for operation in &lowered.program {
            let Op::Input {
                name: Some(name),
                shape,
                ..
            } = operation
            else {
                continue;
            };
            let mut data = filled(&mut state, leaf_len(shape, &symbols));
            match name.as_str() {
                "ids" => data = (0..tokens).map(|token| token as _).collect(),
                "eps" => data = alloc::vec![1e-6; tokens],
                "cached_len" => data = alloc::vec![0.0; 1],
                "lm_head_row" => data = alloc::vec![(tokens - 1) as _],
                _ => {}
            }
            if name.contains(".hc_") || name.starts_with("output_hc_") {
                reference_weights.push((name.clone(), data.clone()));
                let rows = leaf_len(&shape[..1], &symbols);
                let columns = leaf_len(&shape[1..], &symbols);
                if swap_layer0_inject && name == "blk.0.hc_attn_down_inject.weight" {
                    swap_inject_block(&mut data, rows, rank, streams);
                }
                let bound = if name.ends_with("_norm.weight") {
                    data
                } else {
                    transposed(&data, rows, columns)
                };
                named.push((name.clone(), bound));
            } else {
                named.push((name.clone(), data));
            }
        }
        let borrowed: Vec<_> = named
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let mut outputs = alloc::vec![hidden, logits];
        for diagnostic in &lowered.layer_diagnostics {
            outputs.extend([
                diagnostic.mixer_output,
                diagnostic.routed_output,
                diagnostic.shared_output,
            ]);
        }
        let evaluated = crate::cpu::evaluate_named(&lowered.program, &symbols, &borrowed, &outputs)
            .expect("the streamed routed program evaluates on the cpu");

        let leaf = |name: &str| {
            named.iter().find(|(leaf, _)| leaf == name).map_or_else(
                || panic!("{name} is a leaf of the routed program"),
                |(_, data)| data.as_slice(),
            )
        };
        let weight = |name: &str| {
            reference_weights
                .iter()
                .find(|(leaf, _)| leaf == name)
                .map_or_else(
                    || panic!("{name} is a stream weight of the routed program"),
                    |(_, data)| data.as_slice(),
                )
        };
        let ids: Vec<_> = leaf("ids").iter().map(|value| *value as usize).collect();
        let table = leaf("token_embd.weight");
        let lm_head = leaf("output.weight");
        let eps = 1e-6;

        let mut residual: Vec<_> = (0..tokens)
            .flat_map(|token| {
                let row = &table[ids[token] * embedding..][..embedding];
                (0..streams).flat_map(move |_| row.iter().copied())
            })
            .collect();
        for (layer, diagnostic) in lowered.layer_diagnostics.iter().enumerate() {
            let mixer = evaluated
                .get(diagnostic.mixer_output)
                .expect("the mixer output is a requested output")
                .0;
            // the recurrent pre-residual tap is rank-one in the symbolic
            // single-step program; the combine reads it broadcast over tokens.
            let block_out: Vec<_> = if mixer.len() == embedding {
                (0..tokens).flat_map(|_| mixer.iter().copied()).collect()
            } else {
                mixer.to_vec()
            };
            let routed = evaluated
                .get(diagnostic.routed_output)
                .expect("the routed output is a requested output")
                .0;
            let shared = evaluated
                .get(diagnostic.shared_output)
                .expect("the shared output is a requested output")
                .0;
            let ffn: Vec<_> = routed
                .iter()
                .zip(shared)
                .map(|(routed, shared)| routed + shared)
                .collect();

            let (_, inject) = hc_mix_reference(
                tokens,
                streams,
                embedding,
                rank,
                streams,
                &residual,
                weight(&alloc::format!("blk.{layer}.hc_attn_norm.weight")),
                weight(&alloc::format!("blk.{layer}.hc_attn_down_inject.weight")),
                weight(&alloc::format!("blk.{layer}.hc_attn_up.weight")),
                eps,
            );
            let inject = inject.expect("a layer mix carries an inject block");
            let residual_after_mixer =
                hc_combine_reference(tokens, streams, embedding, &residual, &block_out, &inject);
            let narrowed: Vec<_> = residual_after_mixer
                .iter()
                .map(|value| *value as _)
                .collect();

            let (_, ffn_inject) = hc_mix_reference(
                tokens,
                streams,
                embedding,
                rank,
                streams,
                &narrowed,
                weight(&alloc::format!("blk.{layer}.hc_ffn_norm.weight")),
                weight(&alloc::format!("blk.{layer}.hc_ffn_down_inject.weight")),
                weight(&alloc::format!("blk.{layer}.hc_ffn_up.weight")),
                eps,
            );
            let ffn_inject = ffn_inject.expect("a layer mix carries an inject block");
            let combined =
                hc_combine_reference(tokens, streams, embedding, &narrowed, &ffn, &ffn_inject);
            // the program carries the residual at the activation format, so
            // the next layer reads the narrowed combine, not its f64 form
            residual = combined.iter().map(|value| *value as _).collect();
        }
        let (head, no_inject) = hc_mix_reference(
            tokens,
            streams,
            embedding,
            rank,
            0,
            &residual,
            weight("output_hc_norm.weight"),
            weight("output_hc_down.weight"),
            weight("output_hc_up.weight"),
            eps,
        );
        assert!(no_inject.is_none(), "the head mix carries no inject rows");
        let head_last: Vec<_> = head[(tokens - 1) * embedding..][..embedding]
            .iter()
            .map(|value| *value as _)
            .collect();
        // the head leaf is [embedding, vocab] row-major, so a vocab column is strided
        let expected_logits: Vec<_> = (0..vocab)
            .map(|vocab_index| {
                let column: Vec<_> = (0..embedding)
                    .map(|embedding_index| lm_head[embedding_index * vocab + vocab_index])
                    .collect();
                dot(&head_last, &column)
            })
            .collect();

        let hidden_values = evaluated
            .get(hidden)
            .expect("the hidden root is a requested output")
            .0;
        let logits_values = evaluated
            .get(logits)
            .expect("the logits root is a requested output")
            .0;
        let (hidden_max, hidden_beyond) = max_abs_and_beyond(hidden_values, &head, 1e-5);
        let (logits_max, logits_beyond) = max_abs_and_beyond(logits_values, &expected_logits, 1e-5);
        (
            alloc::format!("{hidden_max:.3e}"),
            hidden_beyond,
            alloc::format!("{logits_max:.3e}"),
            logits_beyond,
        )
    }

    /// The routed stream program against the compositional reference: the
    /// mixers and the MoE are already tested on their own, so only the stream
    /// wiring is compared here.
    #[test]
    fn a_two_layer_stream_program_matches_the_reference() {
        let (hidden_max, hidden_beyond, logits_max, logits_beyond) = streamed_routed_case(false);
        assert_eq!(
            hidden_beyond, 0,
            "hidden count beyond tolerance, max abs difference {hidden_max}"
        );
        assert_eq!(
            logits_beyond, 0,
            "logits count beyond tolerance, max abs difference {logits_max}"
        );
    }

    /// The control: layer 0's fused down weight has its two inject columns
    /// exchanged, so the stream program must leave the reference.
    #[test]
    fn a_stream_program_without_the_combine_weight_differs() {
        let (hidden_max, hidden_beyond, _, _) = streamed_routed_case(true);
        assert!(
            hidden_beyond > 0,
            "a swapped inject block must move the streams, max abs difference {hidden_max}"
        );
    }

    /// The tiny stage's extents, as the test descriptor declares them.
    #[derive(Clone, Copy)]
    struct StageGeometry {
        tokens: usize,
        streams: usize,
        embedding: usize,
        heads: usize,
        width: usize,
        conv_kernel: usize,
        dilation: usize,
    }

    /// The stage layer's leaves, in the program's row-major order.
    struct StageWeights<Value> {
        key: Vec<Value>,
        value: Vec<Value>,
        norm_key: Vec<Value>,
        norm_query: Vec<Value>,
        norm_conv: Vec<Value>,
        conv: Vec<Value>,
    }

    /// The scalars a generic reference cannot build without naming its
    /// element type: the two embedding scales, one, the gate's floor, and the
    /// sign the twin changes at zero.
    struct StageScalars<Value> {
        inv_embedding: Value,
        inv_sqrt_embedding: Value,
        one: Value,
        negative_one: Value,
        floor: Value,
        sgn_at_zero: Value,
    }

    /// One grouped RMS norm: over `embedding` per stream, times the
    /// `[embedding, streams]` weight, at the per-token epsilon.
    fn grouped_norm_reference<Value>(
        x: &[Value],
        weight: &[Value],
        eps: &[Value],
        geometry: StageGeometry,
        scalars: &StageScalars<Value>,
        root: impl Fn(Value) -> Value,
    ) -> Vec<Value>
    where
        Value: Copy
            + Default
            + PartialOrd
            + core::ops::Add<Output = Value>
            + core::ops::Mul<Output = Value>
            + core::ops::Div<Output = Value>
            + core::iter::Sum,
    {
        let StageGeometry {
            tokens,
            streams,
            embedding,
            ..
        } = geometry;
        let mut out = alloc::vec![Value::default(); x.len()];
        for (token, eps) in eps.iter().enumerate().take(tokens) {
            for stream in 0..streams {
                let base = (token * streams + stream) * embedding;
                let mean_square: Value = (0..embedding)
                    .map(|i| x[base + i] * x[base + i])
                    .sum::<Value>()
                    * scalars.inv_embedding;
                let inv_rms = scalars.one / root(mean_square + *eps);
                for i in 0..embedding {
                    out[base + i] = x[base + i] * inv_rms * weight[i * streams + stream];
                }
            }
        }
        out
    }

    /// The oracle's stage (`qwen4exp.cpp`'s `build_ple`), in the element type
    /// the leaves carry: the key and value projections, the three grouped
    /// norms, the score, the gate with an exact zero sign, the gated value,
    /// the dilated depthwise convolution with a zero history, and
    /// `hidden + gated + silu(conv)`. `sgn_at_zero` is the oracle's 0; the
    /// twin passes 1 to prove the sign matters at 0.
    #[expect(
        clippy::too_many_arguments,
        reason = "the oracle walk's inputs are the geometry, its three tensors, eps, and the scalar pieces inference cannot build from literals"
    )]
    fn stage_reference<Value>(
        geometry: StageGeometry,
        emb: &[Value],
        hidden: &[Value],
        weights: &StageWeights<Value>,
        eps: &[Value],
        scalars: &StageScalars<Value>,
        root: impl Fn(Value) -> Value,
        sigmoid: impl Fn(Value) -> Value,
    ) -> Vec<Value>
    where
        Value: Copy
            + Default
            + PartialOrd
            + core::ops::Add<Output = Value>
            + core::ops::Sub<Output = Value>
            + core::ops::Mul<Output = Value>
            + core::ops::Div<Output = Value>
            + core::iter::Sum,
    {
        let StageGeometry {
            tokens,
            streams,
            embedding,
            heads,
            width,
            conv_kernel,
            dilation,
        } = geometry;
        let channels = streams * embedding;
        let zero = Value::default();
        let mut key = alloc::vec![zero; tokens * channels];
        let mut value = alloc::vec![zero; tokens * embedding];
        for token in 0..tokens {
            for head in 0..heads {
                for column in 0..width {
                    let row = emb[(token * heads + head) * width + column];
                    let input = head * width + column;
                    for stream in 0..streams {
                        for i in 0..embedding {
                            let slot = (token * streams + stream) * embedding + i;
                            key[slot] = key[slot]
                                + row * weights.key[input * channels + stream * embedding + i];
                        }
                    }
                    for i in 0..embedding {
                        let slot = token * embedding + i;
                        value[slot] = value[slot] + row * weights.value[input * embedding + i];
                    }
                }
            }
        }
        let key = grouped_norm_reference(&key, &weights.norm_key, eps, geometry, scalars, &root);
        let query =
            grouped_norm_reference(hidden, &weights.norm_query, eps, geometry, scalars, &root);
        let mut gate = alloc::vec![zero; tokens * streams];
        for token in 0..tokens {
            for stream in 0..streams {
                let s = (0..embedding)
                    .map(|i| {
                        key[(token * streams + stream) * embedding + i]
                            * query[(token * streams + stream) * embedding + i]
                    })
                    .fold(zero, |sum, product| sum + product)
                    * scalars.inv_sqrt_embedding;
                let sign = if s > zero {
                    scalars.one
                } else if s < zero {
                    scalars.negative_one
                } else {
                    scalars.sgn_at_zero
                };
                let magnitude = if s > zero { s } else { zero - s };
                let clamped = if magnitude > scalars.floor {
                    magnitude
                } else {
                    scalars.floor
                };
                gate[token * streams + stream] = sigmoid(sign * root(clamped));
            }
        }
        let mut gated = alloc::vec![zero; tokens * channels];
        for token in 0..tokens {
            for stream in 0..streams {
                for i in 0..embedding {
                    gated[(token * streams + stream) * embedding + i] =
                        value[token * embedding + i] * gate[token * streams + stream];
                }
            }
        }
        let normalized =
            grouped_norm_reference(&gated, &weights.norm_conv, eps, geometry, scalars, &root);
        let mut out = alloc::vec![zero; tokens * channels];
        for token in 0..tokens {
            for channel in 0..channels {
                let conv = (0..conv_kernel)
                    .filter(|tap| token >= tap * dilation)
                    .map(|tap| {
                        normalized[(token - tap * dilation) * channels + channel]
                            * weights.conv[channel * conv_kernel + (conv_kernel - 1 - tap)]
                    })
                    .fold(zero, |sum, term| sum + term);
                out[token * channels + channel] = hidden[token * channels + channel]
                    + gated[token * channels + channel]
                    + conv * sigmoid(conv);
            }
        }
        out
    }

    /// The routed hybrid with a hashed stage at layer 1 (the recurrent layer)
    /// beside the compositional reference: every block's mixer and MoE is
    /// CPU-evaluated as in [`streamed_routed_case`], and the stage is the
    /// reference's own oracle walk. Position 0's token embedding row and
    /// its seed caches are zeroed, so layer 0 leaves it at zero and layer 1's
    /// stage score is exactly zero there -- the position that tells sgn(0)
    /// apart. Returns the head's max abs difference and count beyond
    /// tolerance, plus the count at that position, formatted for the report.
    fn staged_routed_case(sgn_at_zero: bool) -> (String, usize, usize) {
        let tokens = 5usize;
        // symbol 0 is the token axis, symbol 1 the decode cache length
        let symbols = [tokens as u64, 1];
        let mut descriptor = crate::spec::tests::hybrid_routed_descriptor::descriptor(&[
            LayerKind::Attention,
            LayerKind::Gdn,
        ]);
        let connection = HyperConnection {
            streams: 2,
            rank: 3,
        };
        descriptor.hyper_connection = Some(connection);
        let streams = connection.streams;
        let rank = connection.rank;
        let embedding = descriptor.embedding as usize;
        let (heads, width, conv_kernel, dilation) = (2usize, 4usize, 4u32, 3u32);
        let table_rows = 11usize;
        descriptor.ngram_stage = Some(NgramStage {
            layers: alloc::vec![1],
            heads,
            width,
            table_rows,
            conv_kernel,
            dilation,
        });
        let stage_layer = 1u32;
        let geometry = StageGeometry {
            tokens,
            streams,
            embedding,
            heads,
            width,
            conv_kernel: conv_kernel as usize,
            dilation: dilation as usize,
        };
        let lowered = build_forward(&descriptor).expect("the staged routed hybrid lowers");
        let hidden = lowered.hidden.expect("the head mix is the hidden root");

        let mut state = 0x9e37_79b9_7f4a_7c15;
        let mut named = Vec::new();
        let mut reference_weights = Vec::new();
        for operation in &lowered.program {
            let Op::Input {
                name: Some(name),
                shape,
                ..
            } = operation
            else {
                continue;
            };
            let mut data = filled(&mut state, leaf_len(shape, &symbols));
            match name.as_str() {
                "ids" => data = (0..tokens).map(|token| token as _).collect(),
                "eps" => data = alloc::vec![1e-6; tokens],
                "cached_len" => data = alloc::vec![0.0; 1],
                "ple_rows" => {
                    data = (0..tokens * heads)
                        .map(|index| ((index * 5 + 3) % table_rows) as _)
                        .collect();
                }
                "ple_cache.1.conv_history" => data = alloc::vec![0.0; data.len()],
                _ if name.starts_with("kv_cache.0.") => data = alloc::vec![0.0; data.len()],
                _ => {}
            }
            if name == "token_embd.weight" {
                data[..embedding].fill(0.0);
            }
            if name.contains(".hc_") || name.starts_with("output_hc_") {
                reference_weights.push((name.clone(), data.clone()));
                let rows = leaf_len(&shape[..1], &symbols);
                let columns = leaf_len(&shape[1..], &symbols);
                let bound = if name.ends_with("_norm.weight") {
                    data
                } else {
                    transposed(&data, rows, columns)
                };
                named.push((name.clone(), bound));
            } else {
                named.push((name.clone(), data));
            }
        }
        let borrowed: Vec<_> = named
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let mut outputs = alloc::vec![hidden];
        for diagnostic in &lowered.layer_diagnostics {
            outputs.extend([
                diagnostic.mixer_output,
                diagnostic.routed_output,
                diagnostic.shared_output,
            ]);
        }
        let evaluated = crate::cpu::evaluate_named(&lowered.program, &symbols, &borrowed, &outputs)
            .expect("the staged routed program evaluates on the cpu");

        let leaf = |name: &str| {
            named.iter().find(|(leaf, _)| leaf == name).map_or_else(
                || panic!("{name} is a leaf of the routed program"),
                |(_, data)| data.as_slice(),
            )
        };
        let weight = |name: &str| {
            reference_weights
                .iter()
                .find(|(leaf, _)| leaf == name)
                .map_or_else(
                    || panic!("{name} is a stream weight of the routed program"),
                    |(_, data)| data.as_slice(),
                )
        };

        let ids: Vec<_> = leaf("ids").iter().map(|value| *value as usize).collect();
        let table = leaf("token_embd.weight");
        let per_layer = leaf("per_layer_token_embd.weight");
        let rows: Vec<_> = leaf("ple_rows")
            .iter()
            .map(|value| *value as usize)
            .collect();
        let rows = rows.as_slice();
        let emb: Vec<_> = (0..tokens)
            .flat_map(|token| {
                (0..heads).flat_map(move |head| {
                    per_layer[rows[token * heads + head] * width..][..width]
                        .iter()
                        .copied()
                })
            })
            .collect();
        let emb_reference: Vec<_> = emb.iter().map(|value| (*value).into()).collect();
        let eps_reference: Vec<_> = leaf("eps").iter().map(|value| (*value).into()).collect();
        let stage_weights = StageWeights {
            key: leaf("blk.1.ple_key.weight")
                .iter()
                .map(|value| (*value).into())
                .collect(),
            value: leaf("blk.1.ple_value.weight")
                .iter()
                .map(|value| (*value).into())
                .collect(),
            norm_key: transposed(leaf("blk.1.ple_norm_key.weight"), embedding, streams)
                .iter()
                .map(|value| (*value).into())
                .collect(),
            norm_query: transposed(leaf("blk.1.ple_norm_query.weight"), embedding, streams)
                .iter()
                .map(|value| (*value).into())
                .collect(),
            norm_conv: transposed(leaf("blk.1.ple_norm_conv.weight"), embedding, streams)
                .iter()
                .map(|value| (*value).into())
                .collect(),
            conv: leaf("blk.1.ple_conv1d.weight")
                .iter()
                .map(|value| (*value).into())
                .collect(),
        };
        let eps = 1e-6;
        let inv_sqrt_embedding = 1.0 / libm::sqrt(embedding as _);
        let scalars = StageScalars {
            inv_embedding: inv_sqrt_embedding * inv_sqrt_embedding,
            inv_sqrt_embedding,
            one: 1.0,
            negative_one: -1.0,
            floor: 1e-6,
            sgn_at_zero: if sgn_at_zero { 1.0 } else { 0.0 },
        };

        let mut residual: Vec<_> = (0..tokens)
            .flat_map(|token| {
                let row = &table[ids[token] * embedding..][..embedding];
                (0..streams).flat_map(move |_| row.iter().copied())
            })
            .collect();
        for (layer, diagnostic) in lowered.layer_diagnostics.iter().enumerate() {
            let mixer = evaluated
                .get(diagnostic.mixer_output)
                .expect("the mixer output is a requested output")
                .0;
            // the recurrent pre-residual tap is rank-one in the symbolic
            // single-step program; the combine reads it broadcast over tokens.
            let block_out: Vec<_> = if mixer.len() == embedding {
                (0..tokens).flat_map(|_| mixer.iter().copied()).collect()
            } else {
                mixer.to_vec()
            };
            let staged: Vec<_> = if stage_layer == layer as u32 {
                let hidden: Vec<_> = residual.iter().map(|value| (*value).into()).collect();
                stage_reference(
                    geometry,
                    &emb_reference,
                    &hidden,
                    &stage_weights,
                    &eps_reference,
                    &scalars,
                    libm::sqrt,
                    |value| 1.0 / (1.0 + (-value).exp()),
                )
                .iter()
                .map(|value| *value as _)
                .collect()
            } else {
                residual.clone()
            };
            let (_, inject) = hc_mix_reference(
                tokens,
                streams,
                embedding,
                rank,
                streams,
                &staged,
                weight(&alloc::format!("blk.{layer}.hc_attn_norm.weight")),
                weight(&alloc::format!("blk.{layer}.hc_attn_down_inject.weight")),
                weight(&alloc::format!("blk.{layer}.hc_attn_up.weight")),
                eps,
            );
            let inject = inject.expect("a layer mix carries an inject block");
            let residual_after_mixer =
                hc_combine_reference(tokens, streams, embedding, &staged, &block_out, &inject);
            let narrowed: Vec<_> = residual_after_mixer
                .iter()
                .map(|value| *value as _)
                .collect();

            let routed = evaluated
                .get(diagnostic.routed_output)
                .expect("the routed output is a requested output")
                .0;
            let shared = evaluated
                .get(diagnostic.shared_output)
                .expect("the shared output is a requested output")
                .0;
            let ffn: Vec<_> = routed
                .iter()
                .zip(shared)
                .map(|(routed, shared)| routed + shared)
                .collect();

            let (_, ffn_inject) = hc_mix_reference(
                tokens,
                streams,
                embedding,
                rank,
                streams,
                &narrowed,
                weight(&alloc::format!("blk.{layer}.hc_ffn_norm.weight")),
                weight(&alloc::format!("blk.{layer}.hc_ffn_down_inject.weight")),
                weight(&alloc::format!("blk.{layer}.hc_ffn_up.weight")),
                eps,
            );
            let ffn_inject = ffn_inject.expect("a layer mix carries an inject block");
            let combined =
                hc_combine_reference(tokens, streams, embedding, &narrowed, &ffn, &ffn_inject);
            // the program carries the residual at the activation format, so
            // the next layer reads the narrowed combine, not its activation form
            residual = combined.iter().map(|value| *value as _).collect();
        }
        let (head, no_inject) = hc_mix_reference(
            tokens,
            streams,
            embedding,
            rank,
            0,
            &residual,
            weight("output_hc_norm.weight"),
            weight("output_hc_down.weight"),
            weight("output_hc_up.weight"),
            eps,
        );
        assert!(no_inject.is_none(), "the head mix carries no inject rows");
        let hidden_values = evaluated
            .get(hidden)
            .expect("the hidden root is a requested output")
            .0;
        let (max_abs, beyond) = max_abs_and_beyond(hidden_values, &head, 1e-5);
        let (_, forced) = max_abs_and_beyond(&hidden_values[..embedding], &head[..embedding], 1e-5);
        println!(
            "stage: max abs difference {max_abs:.3e} beyond {beyond}, at the zero-score position {forced}"
        );
        (alloc::format!("{max_abs:.3e}"), beyond, forced)
    }

    /// The hashed stage at layer 1 against the oracle's walk: the
    /// two-layer stream program with the stage's own math in the reference.
    #[test]
    fn a_hashed_stage_matches_the_reference() {
        let (max_abs, beyond, _) = staged_routed_case(false);
        assert_eq!(
            beyond, 0,
            "count beyond tolerance, max abs difference {max_abs}"
        );
    }

    /// The control: the reference takes sgn(0) = 1 instead of the oracle's 0,
    /// so the forced zero-score position must leave it.
    #[test]
    fn a_stage_with_sgn_one_at_zero_differs() {
        let (max_abs, _, forced) = staged_routed_case(true);
        assert!(
            forced > 0,
            "sgn(0) = 1 must move the zero-score position, max abs difference {max_abs}, count {forced}"
        );
    }
}

/// [`append_gqa_cached_layer`]'s Qwen3.5 dense-attention counterpart --
/// same cached-attention/online-softmax shape, three real differences from
/// the oracle (`modeling_qwen3_next.py`'s `Qwen3NextAttention.forward`,
/// `apply_rotary_pos_emb`; cross-checked against llama.cpp's hybrid-model source's own
/// `build_layer_attn`) `append_gqa_cached_layer` has no room for:
///
/// 1. Q/K carry a real per-head width (`attn_head_dim`, this checkpoint's
///    own `attention.key_length`) wider than the rotary width (`rotary_dim`,
///    `rope.dimension_count`) -- RoPE only touches the first `rotary_dim`
///    columns, the remaining `attn_head_dim - rotary_dim` ("pass") columns
///    are concatenated back untouched (`modeling_qwen3_next.py:204-214`,
///    `q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]` ... `q_embed
///    = torch.cat([q_embed, q_pass], dim=-1)`). This module has no
///    concatenation primitive, so the "pass" half is never physically
///    rejoined to the "rot" half -- instead every dot product that would
///    read the concatenated vector (the attention score) is split into a
///    rot-range term plus a pass-range term and summed, which is
///    mathematically identical (`(a‖b)·(c‖d) = a·c + b·d` for disjoint
///    ranges) and is exactly the same disjoint-sum trick this function's
///    own `score_cached_even + score_cached_odd` already uses one level
///    down, one level up.
/// 2. RoPE itself is split-half (NEOX/IMROPE style, `x_rot -> (x[..d/2],
///    x[d/2..])`, GGML_ROPE_TYPE_IMROPE's own `rotate_pairs(n_dims,
///    n_dims/2, ...)`, `ggml/src/ggml-cpu/ops.cpp:6210-6211`), not
///    [`append_gqa_cached_layer`]'s interleaved `(2*i, 2*i+1)` pairing.
///    The checkpoint's declared 3-section MRoPE (`rope.dimension_sections`)
///    collapses to this same plain single-section schedule for text-only
///    input: `ggml_mrope_cache_init`'s own `theta_t`/`theta_h`/`theta_w`
///    tracks are initialized from the SAME position (`llama-graph.cpp`'s
///    `llm_graph_input_pos::set_input`, "the 3 first dims are the same" for
///    a text ubatch) and advance by the identical `theta_scale` every pair
///    index, so `theta_h`/`theta_w` are byte-identical to `theta_t` at
///    every pair regardless of which section claims that pair
///    (`ggml_mrope_cache_init`, `ops.cpp:6027-6037`) -- the declared
///    `[11, 11, 10, 0]` split is real machinery for image/video position
///    streams this checkpoint's text-only forward program never feeds.
/// 3. Q's own projection is `q_proj` fused with a same-width sigmoid gate
///    (`attn_q.weight`'s on-disk width is `2 * query_heads * attn_head_dim`,
///    `modeling_qwen3_next.py:267-268`, `torch.chunk(..., 2, dim=-1)` on the
///    LAST axis of each head's own block, `:295-298`), applied to the
///    attention output right before `o_proj`
///    (`attn_output = attn_output * torch.sigmoid(gate)`,
///    `:325-328`; llama.cpp's hybrid-model source, lines 322-328 runs the identical
///    `ggml_mul(cur, ggml_sigmoid(gate))` before `wo`).
///
/// The full-attention layer [`recurrent_interval_forward_program`] calls once per
/// `full_attention_interval`'th layer -- see it there for the worked
/// example of wiring this builder's cache inputs and outputs.
///
/// Attention block only -- everything up to and including the residual add
/// after `o_proj`, no FFN. [`append_gated_attention_layer`] is a thin
/// wrapper adding the dense-FFN tail on top of this; a caller whose FFN is
/// NOT dense (a routed-MoE checkpoint such as `recurrent-routed`, which carries no
/// `blk.N.ffn_{gate,up,down}.weight` on its attention layers at all) calls
/// this directly and appends its own FFN + residual against the returned
/// node, the same "per-layer builders are pub so a foreign crate can
/// compose them" contract this module's own
/// `public_builders_compose_a_one_layer_forward_program` test proves for
/// [`append_delta_net_mixer`].
///
/// Thin wrapper over [`append_gated_attention_only_with_taps`] for
/// callers that only need the two roots this signature already returned
/// before taps existed -- byte-identical program, since this only reshapes
/// the return value the shared builder already computed
/// (`dense_attention_only_and_with_taps_produce_the_same_program` proves the
/// two builders emit identical `Vec<Op>` for the dense synth fixture).
#[allow(clippy::too_many_arguments)]
pub fn append_gated_attention_only(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    ones: NodeId,
    inv_sqrt_attn_head_dim: NodeId,
    inv_attn_head_dim: NodeId,
    cos_new: NodeId,
    sin_new: NodeId,
    group_ones: NodeId,
    is_future: NodeId,
    cached_len: NodeId,
    group: u32,
    attention_sink: Option<NodeId>,
    rotary_dim: u32,
    attn_head_dim: u32,
    attn_norm_weight: NodeId,
    q_norm_weight: NodeId,
    k_norm_weight: NodeId,
    wq_gate: NodeId,
    wk: NodeId,
    wv: NodeId,
    wo: NodeId,
    k_first_cache: NodeId,
    k_second_cache: NodeId,
    k_pass_cache: NodeId,
    v_cache: NodeId,
    fold: Option<&HadamardFold>,
) -> Result<(NodeId, DenseAttentionRoots), TensorError> {
    let (residual1, taps) = append_gated_attention_only_with_taps(
        program,
        x,
        inv_dim,
        eps,
        ones,
        inv_sqrt_attn_head_dim,
        inv_attn_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        cached_len,
        group,
        attention_sink,
        rotary_dim,
        attn_head_dim,
        Some(attn_norm_weight),
        q_norm_weight,
        k_norm_weight,
        wq_gate,
        wk,
        wv,
        wo,
        k_first_cache,
        k_second_cache,
        k_pass_cache,
        v_cache,
        fold,
    )?;
    Ok((
        residual1,
        (
            taps.rotated_k_new_first,
            taps.rotated_k_new_second,
            taps.k_pass,
            taps.v_new,
        ),
    ))
}

/// Every intermediate a caller needs to bisect
/// [`append_gated_attention_only`]'s attention block against an
/// independent reference, in the order the builder computes them
/// (`spec.rs` just below). Field naming mirrors [`SsmMixerTaps`]'s own
/// convention -- one field per stage, named after the stage, not the local
/// variable that happened to hold it.
///
/// **Split convention for `q_split`/`gate_split`:** this function receives
/// `wq_gate` ALREADY reshaped to expose a head axis (the fused on-disk
/// `blk.N.attn_q.weight`, `2 * query_heads * attn_head_dim` wide, reshaped
/// by the caller to `[embedding, heads, 2*attn_head_dim]` via the same
/// multiply-by-broadcast-ones view [`append_gated_attention_only`]'s
/// caller already uses for `wk`/`wv` -- never a per-head WEIGHT-level slice:
/// splitting a packed quantized weight per head before the real contraction
/// runs breaks `cpu::is_quantized_matmul_operand`'s recognizer,
/// which then derives the packed row length from the wrong axis
/// (`per_head_channel_slice`'s own former call site here, `spec.rs`
/// `qwen35moe_layer3_gated_attention_position0_matches_tapped_reference`
/// RED before this fix). This function itself does the ONE real
/// `qg_raw = x_normed @ wq_gate` contraction, then narrows to `q`/`gate` per
/// head via [`per_head_channel_range`] on that (dense float32) activation,
/// using the PER-HEAD INTERLEAVE convention: each head's own contiguous
/// `2*attn_head_dim` block splits into `[0, attn_head_dim)` (`q_split`) and
/// `[attn_head_dim, 2*attn_head_dim)` (`gate_split`). This matches HF
/// Qwen3.5 (`modeling_qwen3_next.py:267-268,295-298`,
/// `torch.chunk(query_states.view(..., heads, 2*head_dim), 2, dim=-1)` --
/// chunking the LAST axis of a view whose second-to-last axis is `heads` is
/// per-head, not a global halves split across the whole flat width), and is
/// mathematically identical to a fused-then-chunked projection since matmul
/// distributes over disjoint output columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
pub struct DenseAttentionTaps {
    /// `x_normed`: the RMS-normalized dense-attention input consumed by the
    /// q/gate, key, and value projections.
    pub normed: NodeId,
    /// `q_raw`: `x_normed @ wq_gate`, narrowed to `[0, attn_head_dim)` per
    /// head, pre-qk-norm.
    pub q_split: NodeId,
    /// `gate_raw`: `x_normed @ wq_gate`, narrowed to
    /// `[attn_head_dim, 2*attn_head_dim)` per head, pre-sigmoid.
    pub gate_split: NodeId,
    /// `q` after per-head RMSNorm (`q_norm_weight`), full `attn_head_dim` width.
    pub q_normed: NodeId,
    /// `k` after per-head RMSNorm (`k_norm_weight`), full `attn_head_dim` width.
    pub k_normed: NodeId,
    /// first half of the split-half-RoPE-rotated `q` (`rotary_dim/2` wide).
    pub q_rot_first: NodeId,
    /// second half of the split-half-RoPE-rotated `q` (`rotary_dim/2` wide).
    pub q_rot_second: NodeId,
    /// first half of the split-half-RoPE-rotated new-position `k`.
    pub k_rot_first: NodeId,
    /// second half of the split-half-RoPE-rotated new-position `k`.
    pub k_rot_second: NodeId,
    /// scaled, causal-masked attention score against the NEW (uncached) key
    /// -- at position 0 this is the only score that exists.
    pub score_new: NodeId,
    /// softmax-weighted sum over `v` (cached + new), pre-gate.
    pub attended: NodeId,
    /// `sigmoid(gate_split)`, broadcast from kv-heads to query-heads.
    pub gate_sigmoid: NodeId,
    /// `attended * gate_sigmoid`, the value `o_proj`'s matmul consumes.
    pub gated_attended: NodeId,
    /// `gated_attended @ wo`, reduced, before the residual add.
    pub o_proj_out: NodeId,
    /// new-position rotated-and-passed-through key half, first RoPE half --
    /// [`DenseAttentionRoots`]'s own first element, cached for the
    /// next call.
    pub rotated_k_new_first: NodeId,
    /// [`DenseAttentionRoots`]'s own second element.
    pub rotated_k_new_second: NodeId,
    /// [`DenseAttentionRoots`]'s own third element (untouched pass-through `k`).
    pub k_pass: NodeId,
    /// [`DenseAttentionRoots`]'s own fourth element (new-position `v`).
    pub v_new: NodeId,
}

/// The cached range is either a contiguous prefix or selected per query.
/// New rows live in a separate range until the verifier commits them.
pub enum AttentionHistory {
    /// Scalar count of valid rows in the bucket.
    Prefix(NodeId),
    /// Each address is in range. A nonzero current exclusion masks a new
    /// key in addition to the causal mask, never in place of it.
    Selected {
        cached: AttentionSelection,
        exclude_current: Option<NodeId>,
    },
}

impl From<NodeId> for AttentionHistory {
    fn from(length: NodeId) -> Self {
        Self::Prefix(length)
    }
}

/// [`append_gated_attention_only`]'s full implementation, returning
/// every [`DenseAttentionTaps`] intermediate alongside the residual
/// output for a caller that needs to bisect the attention block (q/gate
/// split, qk-norm, rotary, scores, gate, `o_proj`) against an independent
/// reference -- a downstream `recurrent-routed`-shaped consumer's own layer-3
/// position-0 divergence investigation is exactly that caller.
#[allow(clippy::too_many_arguments)]
pub fn append_gated_attention_only_with_taps(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    ones: NodeId,
    inv_sqrt_attn_head_dim: NodeId,
    inv_attn_head_dim: NodeId,
    cos_new: NodeId,
    sin_new: NodeId,
    group_ones: NodeId,
    is_future: NodeId,
    history: impl Into<AttentionHistory>,
    group: u32,
    attention_sink: Option<NodeId>,
    rotary_dim: u32,
    attn_head_dim: u32,
    attn_norm_weight: Option<NodeId>,
    q_norm_weight: NodeId,
    k_norm_weight: NodeId,
    wq_gate: NodeId,
    wk: NodeId,
    wv: NodeId,
    wo: NodeId,
    k_first_cache: NodeId,
    k_second_cache: NodeId,
    k_pass_cache: NodeId,
    v_cache: NodeId,
    fold: Option<&HadamardFold>,
) -> Result<(NodeId, DenseAttentionTaps), TensorError> {
    append_with_history_policy(
        program,
        x,
        inv_dim,
        eps,
        ones,
        inv_sqrt_attn_head_dim,
        inv_attn_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        |_, _| Ok(history.into()),
        group,
        attention_sink,
        rotary_dim,
        attn_head_dim,
        attn_norm_weight,
        q_norm_weight,
        k_norm_weight,
        wq_gate,
        wk,
        wv,
        wo,
        k_first_cache,
        k_second_cache,
        k_pass_cache,
        v_cache,
        fold,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_with_history_policy(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    ones: NodeId,
    inv_sqrt_attn_head_dim: NodeId,
    inv_attn_head_dim: NodeId,
    cos_new: NodeId,
    sin_new: NodeId,
    group_ones: NodeId,
    is_future: NodeId,
    history: impl FnOnce(&mut Vec<Op>, NodeId) -> Result<AttentionHistory, TensorError>,
    group: u32,
    attention_sink: Option<NodeId>,
    rotary_dim: u32,
    attn_head_dim: u32,
    attn_norm_weight: Option<NodeId>,
    q_norm_weight: NodeId,
    k_norm_weight: NodeId,
    wq_gate: NodeId,
    wk: NodeId,
    wv: NodeId,
    wo: NodeId,
    k_first_cache: NodeId,
    k_second_cache: NodeId,
    k_pass_cache: NodeId,
    v_cache: NodeId,
    fold: Option<&HadamardFold>,
) -> Result<(NodeId, DenseAttentionTaps), TensorError> {
    let pass_dim = attn_head_dim - rotary_dim;

    let normed = match attn_norm_weight {
        Some(weight) => rmsnorm(program, x, weight, inv_dim, eps)?,
        None => x,
    };

    // Single full-width `q_proj` reduce against the packed `wq_gate` leaf --
    // `is_quantized_matmul_operand`'s recognizer (`cpu.rs`) only fires
    // correctly when a quantized weight feeds a Multiply directly into an
    // Add-reduce; splitting `wq_gate` PER HEAD first (the old
    // `per_head_channel_slice`-on-the-weight approach) inserted an extra
    // select-then-reduce between the packed leaf and this contraction, which
    // that recognizer folds into the SAME "quantized matmul" shape and then
    // derives `rows`/`k` from the wrong axis pair (`run_reduce_quantized`
    // treats the reduced flat `heads*2*attn_head_dim` axis as the
    // contraction width instead of `embedding`), corrupting every row byte
    // offset. Splitting the ACTIVATION output below instead keeps the
    // packed leaf's only consumer a genuine one-elementwise-then-reduce
    // matmul, then narrows q/gate per head with the same
    // [`per_head_channel_range`] technique `q_pass`/`k_pass` already use on
    // dense float32 activations just below.
    let rotated_input = match fold {
        Some(fold) => Some(fold.rotate_flat(program, normed, fold.embedding(), "s")?),
        None => None,
    };
    let qg_raw = match (fold, rotated_input) {
        (Some(fold), Some(rotated)) => {
            let flat = fold.project_folded(program, rotated, wq_gate, "s", "o")?;
            split_projection(program, flat, "s", fold.kv_heads() * group, attn_head_dim * 2)?
        }
        _ => {
            let qg_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed, "si->shci"), (wq_gate, "ihc->shci")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                qg_product,
                "shci->shci",
                "shc->shci",
            )?
        }
    };
    let q_raw = per_head_channel_range(program, qg_raw, "h", attn_head_dim * 2, 0, attn_head_dim)?;
    let gate_raw = per_head_channel_range(
        program,
        qg_raw,
        "h",
        attn_head_dim * 2,
        attn_head_dim,
        attn_head_dim,
    )?;

    let k_raw = match (fold, rotated_input) {
        (Some(fold), Some(rotated)) => {
            let flat = fold.project_folded(program, rotated, wk, "s", "o")?;
            split_projection(program, flat, "s", fold.kv_heads(), attn_head_dim)?
        }
        _ => {
            let k_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed, "si->sudi"), (wk, "iud->sudi")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                k_product,
                "sudi->sudi",
                "sud->sudi",
            )?
        }
    };

    let v_new = match (fold, rotated_input) {
        (Some(fold), Some(rotated)) => {
            let flat = fold.project_folded(program, rotated, wv, "s", "o")?;
            split_projection(program, flat, "s", fold.kv_heads(), attn_head_dim)?
        }
        _ => {
            let v_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed, "si->sudi"), (wv, "iud->sudi")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                v_product,
                "sudi->sudi",
                "sud->sudi",
            )?
        }
    };

    // `q_norm`/`k_norm` run on the FULL `attn_head_dim` width, before RoPE
    // ever splits it (`modeling_qwen3_next.py:300-301`,
    // `self.q_norm(query_states.view(hidden_shape))` where `hidden_shape`'s
    // last dim is `self.head_dim` = `attn_head_dim`; llama.cpp's hybrid-model source, lines 308-317
    // normalizes `Qcur`/`Kcur` before `ggml_rope_multi` runs).
    let q = rmsnorm_per_head(program, q_raw, q_norm_weight, inv_attn_head_dim, eps, "h")?;
    let k = rmsnorm_per_head(program, k_raw, k_norm_weight, inv_attn_head_dim, eps, "u")?;

    let q_pass = per_head_channel_range(program, q, "h", attn_head_dim, rotary_dim, pass_dim)?;
    let k_pass = per_head_channel_range(program, k, "u", attn_head_dim, rotary_dim, pass_dim)?;

    // "interleaved" in imrope names how frequency sections are assigned, not the
    // element pairing: ggml rotates (i, i + rotary_dim/2) for imrope exactly as
    // for neox (ggml-cpu/ops.cpp `GGML_ROPE_TYPE_IMROPE` -> `rotate_pairs(n_dims, n_dims/2)`).
    let rope_pairing = RopePairing::SplitHalf {
        pairs: rotary_dim / 2,
    };
    let (rotated_q_first, rotated_q_second) =
        fused_rope_pair(program, q, 'h', cos_new, sin_new, rope_pairing)?;
    let (rotated_k_new_first, rotated_k_new_second) =
        fused_rope_pair(program, k, 'u', cos_new, sin_new, rope_pairing)?;

    let group_map_i = alloc::format!("s,{group}*u+g,i->sugi");
    let q_first_grouped = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (rotated_q_first, group_map_i.as_str()),
            (group_ones, "ug->sugi"),
        ],
    )?;
    let q_second_grouped = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (rotated_q_second, group_map_i.as_str()),
            (group_ones, "ug->sugi"),
        ],
    )?;
    let group_map_p = alloc::format!("s,{group}*u+g,p->sugp");
    let q_pass_grouped = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(q_pass, group_map_p.as_str()), (group_ones, "ug->sugp")],
    )?;

    let history = history(program, normed)?;
    let cached_product = |program: &mut Vec<Op>, lhs, cache, axes: &[u16], maps: [&str; 2]| {
        match &history {
            AttentionHistory::Prefix(_) => elementwise_like(
                program, lhs, ScalarOp::Multiply, &[(lhs, maps[0]), (cache, maps[1])],
            ),
            AttentionHistory::Selected { cached, .. } => Ok(cached.product(program, lhs, axes, cache)),
        }
    };
    let query_axes = &[0, 2, 3, 4];
    let score_cached_first_product = cached_product(
        program,
        q_first_grouped, k_first_cache, query_axes, ["sugi->stugi", "tui->stugi"],
    )?;
    let score_cached_first = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_cached_first_product,
        "stugi->stugi",
        "stug->stugi",
    )?;
    let score_cached_second_product = cached_product(
        program,
        q_second_grouped, k_second_cache, query_axes, ["sugi->stugi", "tui->stugi"],
    )?;
    let score_cached_second = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_cached_second_product,
        "stugi->stugi",
        "stug->stugi",
    )?;
    let score_cached_pass_product = cached_product(
        program,
        q_pass_grouped, k_pass_cache, query_axes, ["sugp->stugp", "tup->stugp"],
    )?;
    let score_cached_pass = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_cached_pass_product,
        "stugp->stugp",
        "stug->stugp",
    )?;
    let score_cached_rotated = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (score_cached_first, "stug->stug"),
            (score_cached_second, "stug->stug"),
        ],
    )?;
    let score_cached = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (score_cached_rotated, "stug->stug"),
            (score_cached_pass, "stug->stug"),
        ],
    )?;
    let score_cached_scaled = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (score_cached, "stug->stug"),
            (inv_sqrt_attn_head_dim, "->stug"),
        ],
    )?;
    // `k_first_cache`/`k_second_cache`/`k_pass_cache`/`v_cache` are bound to
    // the CALLER's own bucketed `kv_extent`, not the real `cached_len`
    // (`DenseAttentionPadScratch::fill`'s own doc) -- rows
    // `[cached_len, bound_extent)` are zero-padding, not history. Unlike the
    // `Attention` arm, which excludes that padding via the fused
    // `BoundOpKind::CachedAttention` op's own `cached_key_rows` runtime
    // bound, this graph has no such fusion, so the padding is masked here
    // exactly the way [`causal_mask_merged`] masks its own merged range:
    // `key_index >= cached_len` is invalid, scored `-inf` before either
    // softmax pass sees it.
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    let score_cached_scaled = match &history {
        AttentionHistory::Selected { cached, .. } => match cached.padding {
            None => score_cached_scaled,
            Some((padding, excluded)) => elementwise_like(
                program, score_cached_scaled, ScalarOp::Select,
                &[(padding, "st->stug"), (excluded, "->stug"), (score_cached_scaled, "stug->stug")],
            )?,
        },
        AttentionHistory::Prefix(cached_len) => {
            let cached_key_index = op::append(
                program,
                Op::Iota {
                    dtype: DType::FLOAT32,
                    extent: Extent::Symbolic(1),
                },
            );
            let cached_len_exclusive_bound = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Subtract,
                &[(*cached_len, "->"), (ones, "->")],
            )?;
            let is_cached_padding = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Greater,
                &[
                    (cached_key_index, "t->t"),
                    (cached_len_exclusive_bound, "->t"),
                ],
            )?;
            elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Select,
                &[
                    (is_cached_padding, "t->stug"),
                    (neg_infinity, "->stug"),
                    (score_cached_scaled, "stug->stug"),
                ],
            )?
        }
    };

    let score_new_first_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (q_first_grouped, "sugi->swugi"),
            (rotated_k_new_first, "wui->swugi"),
        ],
    )?;
    let score_new_first = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_new_first_product,
        "swugi->swugi",
        "swug->swugi",
    )?;
    let score_new_second_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (q_second_grouped, "sugi->swugi"),
            (rotated_k_new_second, "wui->swugi"),
        ],
    )?;
    let score_new_second = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_new_second_product,
        "swugi->swugi",
        "swug->swugi",
    )?;
    let score_new_pass_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(q_pass_grouped, "sugp->swugp"), (k_pass, "wup->swugp")],
    )?;
    let score_new_pass = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        score_new_pass_product,
        "swugp->swugp",
        "swug->swugp",
    )?;
    let score_new_rotated = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (score_new_first, "swug->swug"),
            (score_new_second, "swug->swug"),
        ],
    )?;
    let score_new = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (score_new_rotated, "swug->swug"),
            (score_new_pass, "swug->swug"),
        ],
    )?;
    let score_new_scaled = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (score_new, "swug->swug"),
            (inv_sqrt_attn_head_dim, "->swug"),
        ],
    )?;
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    let is_future = match &history {
        AttentionHistory::Selected { exclude_current: Some(exclude), .. } => elementwise_like(
            program, is_future, ScalarOp::Maximum, &[(is_future, "sw->sw"), (*exclude, "sw->sw")],
        )?,
        _ => is_future,
    };
    let score_new_masked = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (is_future, "sw->swug"),
            (neg_infinity, "->swug"),
            (score_new_scaled, "swug->swug"),
        ],
    )?;

    let score_max_cached = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        score_cached_scaled,
        "stug->stug",
        "sug->stug",
    )?;
    let score_max_new = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        score_new_masked,
        "swug->swug",
        "sug->swug",
    )?;
    let global_max = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(score_max_cached, "sug->sug"), (score_max_new, "sug->sug")],
    )?;
    let (global_max, sink_weight) = match attention_sink {
        Some(sink) => {
            let (global_max, sink_weight) =
                append_attention_sink_addend(program, sink, global_max, group)?;
            (global_max, Some(sink_weight))
        }
        None => (global_max, None),
    };

    let shifted_cached = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[
            (score_cached_scaled, "stug->stug"),
            (global_max, "sug->stug"),
        ],
    )?;
    let weights_cached = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(shifted_cached, "stug->stug")],
    )?;
    let shifted_new = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(score_new_masked, "swug->swug"), (global_max, "sug->swug")],
    )?;
    let weights_new = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(shifted_new, "swug->swug")],
    )?;

    let sum_cached = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        weights_cached,
        "stug->stug",
        "sug->stug",
    )?;
    let sum_new = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        weights_new,
        "swug->swug",
        "sug->swug",
    )?;
    let weight_sum = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(sum_cached, "sug->sug"), (sum_new, "sug->sug")],
    )?;
    let weight_sum = add_attention_sink_weight(program, weight_sum, sink_weight)?;
    let inv_weight_sum = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(weight_sum, "sug->sug")],
    )?;

    let attended_cached_product = cached_product(
        program, weights_cached, v_cache, &[0, 1, 2, 3], ["stug->stugd", "tud->stugd"],
    )?;
    let attended_cached = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        attended_cached_product,
        "stugd->stugd",
        "sugd->stugd",
    )?;
    let attended_new_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(weights_new, "swug->swugd"), (v_new, "wud->swugd")],
    )?;
    let attended_new = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        attended_new_product,
        "swugd->swugd",
        "sugd->swugd",
    )?;
    let attended_sum = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (attended_cached, "sugd->sugd"),
            (attended_new, "sugd->sugd"),
        ],
    )?;
    let attended = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(attended_sum, "sugd->sugd"), (inv_weight_sum, "sug->sugd")],
    )?;

    // per-head sigmoid gate, applied to the attention output before `o_proj`
    // (`modeling_qwen3_next.py:325-328`, llama.cpp's hybrid-model source, lines 322-328).
    let group_map_d = alloc::format!("s,{group}*u+g,d->sugd");
    let gate_grouped = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gate_raw, group_map_d.as_str()), (group_ones, "ug->sugd")],
    )?;
    let neg_attn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Negate,
        &[(gate_grouped, "sugd->sugd")],
    )?;
    let exp_neg_attn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(neg_attn_gate, "sugd->sugd")],
    )?;
    let one_plus_exp_attn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(exp_neg_attn_gate, "sugd->sugd"), (ones, "->sugd")],
    )?;
    let sigmoid_attn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(one_plus_exp_attn_gate, "sugd->sugd")],
    )?;
    let gated_attended = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(attended, "sugd->sugd"), (sigmoid_attn_gate, "sugd->sugd")],
    )?;

    let attn_out = match fold {
        Some(fold) => {
            let kv_heads = fold.kv_heads();
            let heads = merge_head_axes(program, gated_attended, "sugd", "s", kv_heads, group, true)?;
            let rotated = fold.rotate_heads(program, heads, kv_heads * group, attn_head_dim, "s")?;
            fold.project_folded(program, rotated, wo, "s", "o")?
        }
        None => {
            let wo_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(gated_attended, "sugd->sugdo"), (wo, "ugdo->sugdo")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                wo_product,
                "sugdo->sugdo",
                "so->sugdo",
            )?
        }
    };

    let residual1 = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(attn_out, "sd->sd"), (x, "sd->sd")],
    )?;

    let taps = DenseAttentionTaps {
        normed,
        q_split: q_raw,
        gate_split: gate_raw,
        q_normed: q,
        k_normed: k,
        q_rot_first: rotated_q_first,
        q_rot_second: rotated_q_second,
        k_rot_first: rotated_k_new_first,
        k_rot_second: rotated_k_new_second,
        score_new: score_new_masked,
        attended,
        gate_sigmoid: sigmoid_attn_gate,
        gated_attended,
        o_proj_out: attn_out,
        rotated_k_new_first,
        rotated_k_new_second,
        k_pass,
        v_new,
    };

    Ok((residual1, taps))
}

/// [`append_gated_attention_only`] plus the dense (non-MoE) SwiGLU
/// FFN tail `recurrent_interval_forward_program`'s own non-routed checkpoints carry on
/// every layer -- see that function for the worked example of wiring this
/// builder's cache inputs and outputs. A caller whose FFN is routed
/// (`recurrent-routed`-shaped) calls [`append_gated_attention_only`]
/// directly instead of this wrapper.
#[allow(clippy::too_many_arguments)]
pub fn append_gated_attention_layer(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    ones: NodeId,
    inv_sqrt_attn_head_dim: NodeId,
    inv_attn_head_dim: NodeId,
    cos_new: NodeId,
    sin_new: NodeId,
    group_ones: NodeId,
    is_future: NodeId,
    cached_len: NodeId,
    group: u32,
    attention_sink: Option<NodeId>,
    rotary_dim: u32,
    attn_head_dim: u32,
    attn_norm_weight: NodeId,
    ffn_norm_weight: NodeId,
    q_norm_weight: NodeId,
    k_norm_weight: NodeId,
    wq_gate: NodeId,
    wk: NodeId,
    wv: NodeId,
    wo: NodeId,
    w_gate: NodeId,
    w_up: NodeId,
    w_down: NodeId,
    k_first_cache: NodeId,
    k_second_cache: NodeId,
    k_pass_cache: NodeId,
    v_cache: NodeId,
    fold: Option<&HadamardFold>,
) -> Result<(NodeId, DenseAttentionRoots), TensorError> {
    let (residual1, roots) = append_gated_attention_only(
        program,
        x,
        inv_dim,
        eps,
        ones,
        inv_sqrt_attn_head_dim,
        inv_attn_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        cached_len,
        group,
        attention_sink,
        rotary_dim,
        attn_head_dim,
        attn_norm_weight,
        q_norm_weight,
        k_norm_weight,
        wq_gate,
        wk,
        wv,
        wo,
        k_first_cache,
        k_second_cache,
        k_pass_cache,
        v_cache,
        fold,
    )?;

    let normed2 = rmsnorm(program, residual1, ffn_norm_weight, inv_dim, eps)?;

    let (ffn_gate, up) = match fold {
        Some(fold) => {
            let rotated = fold.rotate_flat(program, normed2, fold.embedding(), "s")?;
            (
                fold.project_folded(program, rotated, w_gate, "s", "g")?,
                fold.project_folded(program, rotated, w_up, "s", "g")?,
            )
        }
        None => {
            let gate_product2 = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed2, "sd->sdg"), (w_gate, "dg->sdg")],
            )?;
            let ffn_gate = reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                gate_product2,
                "sdg->sdg",
                "sg->sdg",
            )?;
            let up_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed2, "sd->sdg"), (w_up, "dg->sdg")],
            )?;
            let up = reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                up_product,
                "sdg->sdg",
                "sg->sdg",
            )?;
            (ffn_gate, up)
        }
    };

    let neg_ffn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Negate,
        &[(ffn_gate, "sg->sg")],
    )?;
    let exp_neg_ffn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(neg_ffn_gate, "sg->sg")],
    )?;
    let one_plus_exp_ffn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(exp_neg_ffn_gate, "sg->sg"), (ones, "->sg")],
    )?;
    let sigmoid_ffn_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(one_plus_exp_ffn_gate, "sg->sg")],
    )?;
    let silu_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(ffn_gate, "sg->sg"), (sigmoid_ffn_gate, "sg->sg")],
    )?;
    let ffn_hidden = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(silu_gate, "sg->sg"), (up, "sg->sg")],
    )?;

    let ffn_out = match fold {
        Some(fold) => {
            let rotated = fold.rotate_flat(program, ffn_hidden, fold.feed_forward(), "s")?;
            fold.project_folded(program, rotated, w_down, "s", "d")?
        }
        None => {
            let down_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(ffn_hidden, "sg->sgd"), (w_down, "gd->sgd")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                down_product,
                "sgd->sgd",
                "sd->sgd",
            )?
        }
    };

    let x_next = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(ffn_out, "sd->sd"), (residual1, "sd->sd")],
    )?;

    Ok((x_next, roots))
}
