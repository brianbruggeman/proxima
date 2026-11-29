# 08: the IR, from the lowest algebra up

Omega has no IR of its own. The IR is `proxima-tensor`'s program (`Vec<Op>`, `proxima-tensor/src/op.rs:208`) and its resolved form (`Vec<BoundOp>`, `proxima-tensor/src/bind/types_layout_boundop.rs:199`). A backend reads a `BoundOp` and writes its machine's text. This page builds both from the bottom, so you can say what any op is made of and what a lowering must do with it.

You need Rust and nothing else. Every claim has a `file:line`; paths are from the repo root. Every name is public API except those marked as a private test fixture.

## 1. The lowest algebra

A program is a flat `Vec<Op>`. A reference is a `NodeId`, a position in that vector, and may only point backwards (`op.rs:3-17`). `Op` has five variants (`op.rs:208-299`):

| variant | what it is |
|---|---|
| `Input` | a leaf: data enters, by name (`op.rs:218`) |
| `Elementwise` | a map: one `ScalarOp` over an index space (`op.rs:227`) |
| `Reduce` | a fold of one `ScalarOp` over axes (`op.rs:237`, struct at `op.rs:184`) |
| `Iota` | a leaf: `output[i] = i` (`op.rs:264`) |
| `Constant` | a leaf: one literal in every element (`op.rs:294`) |

`ScalarOp` (`op.rs:77`) is the machine's scalar vocabulary: 17 variants, `Identity Add Subtract Multiply Divide Maximum Minimum Negate Reciprocal Exponential Logarithm SquareRoot Tanh Erf Greater Equal Select`. It is closed on purpose: `gelu` is several elementwise ops, not a variant (`op.rs:67-73`). `ScalarOp::arity` gives the operand count (`op.rs:112`); `is_associative` says whether a fold may be reordered (`op.rs:139`).

Every op carries a `dtype: DType` (`Op::dtype`, `op.rs:331`). `DType` is `Bool` or `Layout(FloatLayout)` (`proxima-numeric/src/dtype.rs:12-15`). A `FloatLayout` (`proxima-numeric/src/float_layout.rs:93`) is the structure of one number: `exponent_bits`, `mantissa_bits`, `specials`, `bias_override`, `sign`, `nan`. An integer is the layout with zero exponent bits (`float_layout.rs:88-90`). So a new element type is a layout constant, not a new variant (`dtype.rs:3-7`). Note the spelling: `DType::FLOAT32` is `FloatLayout::BF32` (`dtype.rs:72`, `float_layout.rs:164`), binary32 with exponent 8 and mantissa 23.

`DType` names only one-number formats. The wider `NumericFormat` also has `Block` (a run of codes under a shared scale, `BlockLayout`) and `Levels` (`proxima-numeric/src/format.rs:295-297`). A quantized weight such as Q4_K is a `NumericFormat`, and no `DType` can say it. Remember this for section 5.

## 2. Composition and addressing

Two things turn single scalar ops into tensor ops: how an operand is addressed, and how bodies chain.

**Addressing.** In a program an operand carries an `IndexMap` (`proxima-tensor/src/map.rs:218`): `Affine(IndexPattern)`, or `Computed` for a data-dependent index, which is how gather needs no op of its own (`map.rs:164-167`). An `IndexPattern` says which iteration axis feeds each operand axis. `map::projection(3, &[0, 2])` reads axes 0 and 2 of a three-axis space (`map.rs:351`). A pattern that reorders is a transpose; one that skips an axis is a broadcast (`map.rs:348-349`, `op.rs:224-226`).

After binding, the pattern becomes a `Layout`: a `base` offset and one `stride` per iteration axis, 0 for an axis the operand does not vary along (`types_layout_boundop.rs:5-20`). The address is `base + sum(index * stride)` (`Layout::offset_of`, `types_layout_boundop.rs:25`). Same idea as `torch.Tensor.stride()`.

**Bodies.** `ComposedBody` is an ordered list of `BodyStep { op: ScalarOp, args }`; the last step is the result (`types_layout_boundop.rs:97-110`). An arg is `StepArg::Operand(slot)` or `StepArg::Step(earlier)` (`types_layout_boundop.rs:90-93`), backwards only, the same rule as `NodeId`. An unfused op is the one-step case, `ComposedBody::leaf(op)` (`types_layout_boundop.rs:116`). So the whole fusion machinery is one shape: a short list of scalar ops.

## 3. The two general ops

**`Elementwise`**: for every point of an index space, read each operand at its address, apply the body, write one value (`op.rs:227-232`).

**`Reduce`**: for every output point, fold the operand over the axes the output drops, starting from `init` (`ReduceInit`, `op.rs:151`), combining with `body`. `Keep::Reduce` keeps the last accumulator; `Keep::Scan` keeps every prefix, so a scan is a reduce and not a separate op (`op.rs:165-178`). A data-dependent `out_map` makes it a scatter (`op.rs:234-236`). The bound form records the accumulator's own format in `accumulator: DType` (`types_layout_boundop.rs:552`): a norm sums in f64 while its elements are f32.

**A matmul is a `Reduce` over a product body.** The program is two ops, quoted from the test fixture `matmul_program` (private, `proxima-tensor/src/bind/tests.rs:1877-1921`):

```rust
// iteration axes: 0 = row, 1 = column, 2 = contraction
let product = append(&mut program, Op::Elementwise {
    dtype: DType::FLOAT32, body: ScalarOp::Multiply,
    operands: vec![(lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                   (rhs, IndexMap::Affine(map::projection(3, &[2, 1])))],
    name: None });
let sum = append(&mut program, Op::Reduce(Reduce {
    dtype: DType::FLOAT32, body: ScalarOp::Add, init: ReduceInit::Zero,
    operand: product,
    in_map:  IndexMap::Affine(map::projection(3, &[0, 1, 2])),
    out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
    keep: Keep::Reduce, name: Some("matmul".into()) }));
```

Binding fuses the two into one op. The test `matmul_resolves_to_one_fused_op_not_two` asserts one `BoundOp`, kind `Reduce`, whose `element_body` is the multiply (`proxima-tensor/src/bind/tests.rs:1958-1985`). The crate says the same in one line: "`matmul` is a `Reduce(+)` over an `Elementwise(*)`" (`proxima-tensor/src/lib.rs:44`). There is no matmul op.

## 4. Fused forms

`BoundOpKind` (`types_layout_boundop.rs:277`) has 12 variants: the two general ops, two leaves, and eight fused forms. A fused form is a pattern of layers 1-3 collapsed so a backend can write one kernel. Each is still defined by the ops it replaces; that unfused chain is its reference.

| `BoundOpKind` | in terms of sections 1-3 |
|---|---|
| `Elementwise` (`:490`), `Reduce` (`:512`) | the two general ops, with fused bodies. `Reduce` also fuses a prologue (`element_body`) and an epilogue (`epilogue_body`) |
| `Iota` (`:718`), `Constant` (`:722`) | the two leaves, resolved |
| `ElementwiseTwin` (`:503`) | two `Elementwise` over one operand list, two outputs, one dispatch |
| `RoundBatchedReduce` (`:624`) | `round_count` sibling `Reduce`s differing only in the gather index, plus a round axis |
| `CachedAttention` (`:349`) | score fold, softmax, value fold over a KV cache (softmax is two reduces and three elementwise, `lib.rs:44-45`) |
| `CachedSoftmaxWeights` (`:693`) | the softmax-normalize stage of that chain alone |
| `GatedDeltaNet` (`:402`) | one recurrence step, a chain of about twelve ops (`:344-346`) |
| `MoeTopK` (`:461`) | unrolled rounds of argmax-with-exclusion: `Equal`, `Multiply`, `Reduce(Maximum)` (`:405-410`) |
| `TopFractionSelect` (`:483`) | `spec::top_fraction_mask`: a 0/1 mask on the `keep_count` highest scores (`:456-459`) |
| `BlockQuantize` (`:730`) | dense f32 to blocks of a `BlockLayout`; no program op yields it, a backend derives it (`:705-706`) |

Each fused form's parameters sit on the variant, so a backend admits a form by data and never by a branch; `CachedAttention`'s `planes` and `arithmetic` are the worked case (`types_layout_boundop.rs:126-128`, `:142-144`).

## 5. Binding

`BoundOp` (`types_layout_boundop.rs:206-230`) adds what a program leaves open:

| field | meaning |
|---|---|
| `node: NodeId` | the program op it answers for |
| `dtype: DType` | its output element type, copied from `Op::dtype` (`:211-215`) |
| `extents: Vec<u64>` | the resolved iteration space; symbolic extents are now numbers (`:216-220`) |
| `kind: BoundOpKind` | section 4. Operands are `BoundOperand` (`:58`), `(NodeId, Layout, Option<Lookup>, Option<NumericFormat>)`: an address, gather addressing when the index is computed (`Lookup`, `:51`), and the format the operand reads |

`bind` builds them from a program and its inferred shapes (`proxima-tensor/src/bind/gdn_moe_fusion_apply.rs:20`; `bind_unfused` at `:7` skips fusion).

**Where each operand's format comes from.** The output's format is `BoundOp.dtype`. An operand's format is the fourth slot of its `BoundOperand`, read with `operand_formats` (`proxima-tensor/src/bind/types_layout_boundop.rs:1041`):

- A float operand: its slot is `None`; the `dtype` of the `BoundOp` or `Op::Input` that produced it is its format.
- A quantized weight: bytes that arrive beside the program as `QuantizedBlock::Packed { codec, bytes }` (`proxima-tensor/src/cpu/epilogue.rs:1460-1466`). The slot holds that `codec`. `Codec` is a re-export of `NumericFormat` (`proxima-numeric/src/lib.rs:46-48`).

The slot is stamped once, at bind. Every bind entry ends in `stamp_formats` (`proxima-tensor/src/bind/leaf_formats.rs:65`), which sets each read source to the format its leaf's block declared, and `LeafFormats` is built only from blocks (`from_blocks`, `proxima-tensor/src/bind/leaf_formats.rs:30`), so the bytes and the format cannot disagree. Each omega driver builds it from the blocks it was handed and passes it in `BindConfig` (`omega/src/bind_plan.rs:34`). `bind_plan` (`omega/src/bind_plan.rs:133`) then runs one admission check, `admit_formats` (`omega/src/bind_plan.rs:181`), asking the executor's facts whether it reads every stamped format: an executor granting `Form::DecodedOperands` (`proxima-tensor/src/bind/executes.rs:63`, the CPU) reads what `DecodePlan` decodes, and any other reads what a dialect renders (`reads_format`, `omega/src/bind_plan.rs:173`). A lowering reads the format off the operand it is lowering, so a format reaches a kernel as a parameter of the op, with no side table and no choice in code. `BlockQuantize` is the one kind that carries a layout (`proxima-tensor/src/bind/types_layout_boundop.rs:713`), and its own docs say it has no `NumericFormat` (`:871-873`).

## 6. Lowering is a transform into an instruction set

Lowering reads a `BoundOp` and writes text in a target language. Two shared pieces already do this for numeric formats. The axis roles of a two-operand reduce have one reading, `axis_ownership` (`proxima-tensor/src/bind/product_contraction.rs`): every product, unit-batched and dense-batched reader derives from it, so Metal, CUDA/HIP, WGSL and the CPU give each output axis the same role. The reading carries three roles only the CPU executes: a selection axis (a reduced axis the expert route strides, the selected-expert axis of a down projection folded with its combine), a replicated position (an output position no operand strides over an extent above one) and a routed feature position (a feature position the expert route also moves along, so the route picks the slab its row is read from). `ProductContraction::plain_roles` declines all three, so every GPU reader sees the role set it always saw, and `run_reduce_quantized` (`proxima-tensor/src/cpu/run_reduce_scan.rs`) takes its rows, batch and selection axes from the same reading instead of its own stride loop.

**`Dialect`** (`omega/src/render/dialect.rs:28`) spells tokens only: scalar and integer type names, literals, casts, bit reinterpretation, six intrinsics (`Intrinsic`, `omega/src/render/dialect.rs:15`), a function head, a declaration, a select, a branch. Three impls:

| target | type | impl |
|---|---|---|
| Metal | `Msl` | `omega/src/msl/dialect.rs:19` |
| CUDA and HIP | `Cuda` | `omega/src/backend/cuda/dialect.rs:61` (one dialect; only the bfloat name differs, `:1-7`) |
| WGSL | `Wgsl` | `omega/src/backend/wgpu/dialect.rs:30` |

`Dialect::dot` (`omega/src/render/dialect.rs:52`) spells the dialect's own vector dot of 2 to 4 lanes in a hardware row (Metal and WGSL; CUDA returns `None`), and `render::dot_tile` (`omega/src/render/dot.rs:20`) chunks a run four lanes at a time through it, falling back to the `Intrinsic::Fma` chain, so the Metal q4_K product fold and every other backend lower a `Reduce(Add)` over `Multiply` from one function.

`Dialect::load` (`omega/src/render/dialect.rs:64`) spells one aligned little-endian unsigned load of 1, 2, 4 or 8 bytes (`None` where the dialect cannot, WGSL except 4). The plan that picks each plane's unit width and count from `Plane` and `block_bytes` is `run_plane` (`proxima-numeric/src/run_plan.rs:121`): a plane whose first radix-above-one digit `count` divides is linear in the lane, its unit is the widest load that divides the block-relative byte alignment of every run, is spelled by the dialect's load widths and stays inside the block. `render::run` (`omega/src/render/block.rs:1038`) emits one function per value: `{name}_scale` and `{name}_term` once per run, `{name}_codes_{p}_{k}` (unit `k` of hoisted plane `p`) and `{name}_phase_{p}` (`address(index) % 8`) once per run, then `{name}_level` and `{name}_lane` per lane, which take the units and phases and extract each lane's code by shift and mask. `render::run_call` (`omega/src/render/block.rs:1101`) is the call site the CUDA chunk schedule emits through, built from the same hoisted list (`run_hoisted`, `proxima-numeric/src/run_plan.rs:181`) so the functions and the call cannot disagree. `render::run_levels_call` (`omega/src/render/block.rs:1125`) is the same call split before the scale join: it fills the unscaled `{name}_level` lanes and sets the run's scale and term, for a schedule that applies them outside its multiply (`value = scale * level + term`). The CUDA tensor-core tile reads its weight that way when `level_exact_in` (`proxima-numeric/src/int8_dot.rs:96`) holds for the target's `mma_operand`, through `run_call` and a high/low split when it does not, and by a raw copy when a scalar is the operand itself; `mma_admits` (`omega/src/cuda/mma_gemm.rs:96`) admits a format by `render::run_admits(format, 16)` and the grant, never by name. A plane the plan declines keeps the per-lane byte reads.

**`render::load` and `render::store`** (`omega/src/render/layout.rs:354`, `:551`) take a `FloatLayout` and render the function that decodes or encodes its code in integer steps, generic over `D: Dialect`. They are the CPU algorithm in `proxima_numeric::float_layout_codec::{decode, encode}` rendered step for step (`omega/src/render/mod.rs:1-8`). Metal calls them at `omega/src/msl/layout_render.rs:147,157`; CUDA at `omega/src/cuda_layout.rs:28,44`. The only `Wgsl` callers are tests (`omega/src/layout_text_tests.rs:83,87`). `render::Refusal` says why a layout cannot be spelled (`omega/src/render/refusal.rs:5`).

The common bind records each operand's producer dtype (`omega/src/bind_plan.rs:254`, `omega/src/lowering.rs:204`). A routed contraction exposes that dtype and the numeric policy through `Bound::routed_input` (`omega/src/bind_plan.rs:51`). A schedule can stage the same input layout, or use an explicit conversion when the policy grants input rounding. Metal's grouped GEMM uses its actual buffer layout and respects that contract at staging (`omega/src/msl/emit_and_classify.rs:1955`). CUDA's routed tensor-core schedule declines its half conversion when the contract disallows it (`omega/src/cuda.rs:525`). That guard covers routed packed contractions. Dense contractions keep their existing admission rules.

That is the target shape: a backend is a `Dialect` plus shared steps. Machines differ in facts, not code. Matrix-unit shapes and the formats they accept, wave width, shared-memory size and async copy are device data that the shared lowering reads. The instruction words are the dialect's spelling. If a backend lags its incumbent, the fix is a missing fact or schedule transform in the shared lowering, never a per-backend kernel.

**`lower`** (`omega/src/lowering.rs:186`, re-exported at `omega/src/lib.rs:164`) is the stage between bind and render. For every `BoundOp` it writes `reduce_admits_tree` and `reduce_folds_as_tree` (`proxima-tensor/src/bind/types_layout_boundop.rs:225,229`) from the op's shape, the numeric policy and `Executes::reduce` (`proxima-tensor/src/bind/executes.rs:326`), an `Option<ReduceLimits>` (`proxima-tensor/src/bind/executes.rs:252`); a `RoundBatchedReduce` is scheduled the same way, from its per-round fold (its extents are round 0's own), and the Metal round-zero rebuild (`round_zero_reduce_bound`, `omega/src/msl/emit_and_classify.rs:476`) copies the two fields onto the `Reduce` it renders; the backends read the two fields and none decides the cooperative reduce itself. `lower` also writes `BoundOp::contraction_form` (`proxima-tensor/src/bind/types_layout_boundop.rs:253`) for every two-operand `Reduce` that has a weight slot (`contraction_slot`, `omega/src/lowering.rs:355`), from the unit-batched reading and the plan's `Executes::contraction`; Metal's `classify_tiled_gemm` and CUDA's `mma_gemm_plan_for` read the field and neither calls `contraction_form` itself, and a backend reads an absent form as `Rowwise`. `lower` also writes `BoundOp::batched_contraction_form` (`proxima-tensor/src/bind/types_layout_boundop.rs:258`), the form of the per-matrix contraction (the dense-batched reading, whose token total is the extent of its one tile token axis, where the whole-op `contraction_form` reads the product of every token axis) for an op whose operands are unpacked (`dense_batched_form`, `omega/src/lowering.rs:328`), from the plan's `Executes::contraction`; Metal's `classify_dense_batched_gemm` reads it, and keeps only the grid decision (`DENSE_TILED_MIN_THREADGROUPS`). `lower` also writes the packed int8 staged matvec's schedule, `staged_matvec_rows`, `staged_matvec_in_group_memory` and `staged_matvec_per_gather_slot` (`proxima-tensor/src/bind/types_layout_boundop.rs`), from the op's packed format (`int8_dot_shape`), the policy and `Executes` (`activation`, `multiprocessors`, `stage_budget_bytes`); CUDA's `staged_matvec_plan` (`omega/src/cuda/staged_matvec.rs`) only reads those fields and keeps the render refusals (`block_dot_i8`, `readable_activation_layout`), and `lowered_staged_matvec_schedule_agrees_with_the_cuda_dot_over_every_packed_format` holds the lowered rows within the codec's own dot rows. `lower` also picks the packed-row matvec's activation rows per fold, `activation_rows_per_fold` (the smallest power of two holding the op's token rows, capped at `Executes::activation_rows_per_fold`, which Metal fills from `sized::PACKED_ROW_ACTIVATION_GROUP`), for every two-operand `Reduce` with one packed operand; Metal's identity key, dispatch grid and multi-row body read that one field, and its own `packed_row_activation_cap` is gone. `lower` also writes the packed-row matvec's K split and lane run for the same population, `packed_row_k_split`, `packed_row_k_split_rows` and `packed_row_lane_run_bytes` (`proxima-tensor/src/bind/types_layout_boundop.rs:263,266,270`; `packed_row_schedule`, `omega/src/lowering.rs:276`), from the weight's own layout, the policy's `DequantScaleFactoring` and `TreeReduce` grants and the `Executes` packed-row facts, each `None` on facts that carry none; nothing reads them yet, and `lowered_packed_row_split_and_lane_run_equal_metals_geometry_over_every_packed_format` holds them equal to Metal's `packed_row_geometry` and `packed_row_lane_run`. Each backend supplies the facts: Metal in `executes_for` (`omega/src/msl/executes.rs:28`, built from the plan's `EmitKnobs`; `executes` at :75 is the default-knob form), WGSL in `executes_for_caps` (`omega/src/wgpu_driver.rs:243`), CUDA and the CPU executor `None` (no `with_reduce`; `Executes::CPU` sets `reduce: None`). It runs once per bound program: Metal binds and lowers from the entry through the shared `bind_lowered`: `plan_metal_blocks` (`omega/src/backend.rs:2414`, run by `plan_with_placed_inputs` and `plan_named_with_config_and_placed_inputs`, so by every public Metal planner) narrows the program, calls `bind_lowered::<MetalError>` at `omega/src/backend.rs:2433` with the facts its `RebindContext` carries (`facts`, set from Metal's `executes_for` of the plan's emit knobs, taken once where the entry builds the context, `omega/src/metal/configured.rs:94`, `omega/src/metal/execute_and_hazards.rs:71`; the knobs the plan renders under and the packed-row geometry facts `lower` will read are one record) and `check_block_contract` (`omega/src/metal/prepare_uniforms_pack.rs:68`: pairing, dtype gate, output ids) as `check_shapes`, then hands the lowered program to the driver's `plan_lowered` (`omega/src/metal/execute_and_hazards.rs:88`), which runs `prepare_lowered` (`omega/src/metal/prepare_uniforms_pack.rs:248`); its own rewrites there (`prune_dead` :369, `promote_output_placed_nodes` :401, `fuse_twin_elementwise` :413, `coalesce_reduce_dims` :418, the wavefront reorder) leave `lower`'s inputs unchanged (`lowering_inside_the_shared_bind_equals_lowering_after_metals_rewrites`, `omega/src/metal/bind_and_lower_tests.rs`), so the old separate `lower` call is gone; rebind still binds and lowers the refitted ops itself through `prepare_bound` (`bind_and_lower`, `omega/src/metal/prepare_uniforms_pack.rs:223`) with the plan's own `RebindContext::facts`, never the ambient `executes()`, and refit's `lower` at `omega/src/metal/refit_rows.rs:40` under those same facts is the one post-rewrite run, after the row template rewrote the extents; WGSL through the shared `bind_lowered` (`omega/src/bind_plan.rs:372`, its back half `bind_and_lower` at `omega/src/bind_plan.rs:410`, `lower` at :409 under `bound.policy`), which the entry runs: `plan_wgpu_blocks` (`omega/src/backend.rs:2492`) probes the adapter (`probe_adapter`, `omega/src/wgpu_driver.rs:381`), calls `bind_lowered` at `omega/src/backend.rs:2506` with `executes_for_caps` facts, then hands the lowered program to the driver's `plan_lowered` (`omega/src/wgpu_driver.rs:475`), which only opens the device and renders; `wgpu_driver`'s public planners call the same `plan_wgpu_blocks`, CUDA and HIP bind from the entry the same way: `plan_cuda_blocks` (`omega/src/backend.rs:2555`), run by `plan_named_cuda`, `plan_named_hip` and the CUDA/HIP arms of `plan_configured_gpu` and by the driver's four public planners through `plan_with_options`, reads the facts from the opened driver's runtime (`GpuRuntime::executes`), binds and lowers through `bind_cuda_lowered` (`omega/src/cuda_driver.rs:827`, one `bind_lowered` call, also called by `probe_bound_graph`, `omega/src/cuda_driver.rs:2455`) at `omega/src/backend.rs:2575`, then hands the lowered program to the driver's `plan_lowered` (`omega/src/cuda_driver.rs:1537`), which keeps only `validate_resolved` and the device work, while refit and rebind (`omega/src/cuda_driver.rs:3081,3294`) bind and lower through the same back half `bind_and_lower` (`bind_shared`, `omega/src/cuda_driver.rs:3298`) on the retained leaf formats and `self.driver.runtime().executes()`; the public emit entries lower an unlowered op themselves, under `executes_for` of the knobs they hold (`omega/src/msl/emit_and_classify.rs:102`, `omega/src/cuda.rs:308,319`). The CPU step plan binds through the same stage: `cpu_step_plan` (`omega/src/cpu_step.rs:40`), the one constructor at every construction site (`omega/src/backend.rs:1014,2157,2193`, `proxima-model-interop/src/generate/residency_caches.rs:6497`), supplies `CpuStepPlan` a binder, `cpu_step_binder` (`omega/src/cpu_step.rs:18`, `bind_and_lower` under exactly `Executes::CPU` at :27), and a finish, `cpu_step_finish` (`omega/src/cpu_step.rs:32`, the shared layout correction then `lower`), which re-lowers ops a refit patched so a refit leaves what a full bind would. The CPU plan caches its lowered program: `CpuPlan::bind_memo` (`omega/src/backend.rs:1373`) holds the shapes, effective outputs, step options and leaf formats the binder was handed beside the ops it returned, and `memoized_cpu_bind` (`omega/src/backend.rs:2259`) returns a clone on a key match, otherwise calls `cpu_step_binder` (:2275) and stores an `Ok` result; the closure `memoized_binder` in `execute_plan_named_cpu` (`omega/src/backend.rs:2323`, the closure at :2331) is a call to it, so a second execute with the same inputs adds 0 to `BIND_AND_LOWER_CALLS` and the budget check and `prepare_step` binds inside one execute share the entry; the binder parameter is `FnMut` to allow it (`proxima-tensor/src/cpu/quantized_eval.rs:523`). A measured CPU candidate's identity is that same program: `fill_candidate_identity` (`omega/src/backend.rs:1178`) calls `CpuPlan::lowered_ops` (`omega/src/backend.rs:2291`), which derives the key the configured evaluation derives (`step_bind_request`, `proxima-tensor/src/cpu/quantized_eval.rs:710`: inferred shapes, planning outputs, `LeafFormats::from_blocks`; the plan's `TensorExecutionConfig` gives the `StepOptions`) and binds through `memoized_cpu_bind`, so the identity's `resolved_op_count` and `kernel_identities` describe the ops the plan runs, packed formats included, and the warmup and measurement executes hit the entry the identity filled: one bind over a CPU candidate's identity, warmup and measurement. A step plan with no execution config binds inside its own step on first execute, exposes no ops before then, and gets no identity from this path. Every other CPU bind takes the same supplied binder: the configured per-call evaluation (`evaluate_quantized_named_with_config`, `proxima-tensor/src/cpu/quantized_eval.rs:515`, binder threaded to `prepare_step` at :544) and the envelope binds (`cpu_tensor_reserved_bytes` :1483, `validate_host_tensor_budget` :1523), which omega's callers (`omega/src/backend.rs:997,1213,2275`) fill with `cpu_step_binder`; the layout correction the shared stage makes redundant lives in the default binder `bind_step_ops` (`quantized_eval.rs:821`) and its refit finish `finish_step_ops` (:813), no longer in `assemble_step`. The routed-expert collapse inside that token count has one floor, the `Executes::contraction` fact (`tiled_min_tokens`; Metal fills it from `sized::TILED_GEMM_MIN_TOKENS`), and a device that reports none collapses nothing; a split `token_split` declines reads one token row. This is the first decision moved into `lower`; every other decision is still made inside each backend.

Not everything has reached that shape yet. The map of debt:

| not yet a transform | where |
|---|---|
| `ScalarOp` to text is written three times; `Dialect` has no method for it | `omega/src/wgsl.rs:753`, `omega/src/cuda.rs:2277`, `omega/src/msl/signature_tokens_prelude.rs:632` |
| each backend's own elementwise body | `omega/src/msl/elementwise_reduce_core.rs:5`, `omega/src/wgsl.rs:1334`, `omega/src/cuda.rs:2976` |
| each backend's own reduce body | `omega/src/msl/elementwise_reduce_core.rs:330`, `omega/src/wgsl.rs:1425`, `omega/src/cuda.rs:4312` |
| fused forms rendered per backend; WGSL declines them (`UnsupportedOpKind`) | Metal `omega/src/msl/cached_attention_render.rs`, CUDA `omega/src/cuda_cached_attention.rs`, WGSL `omega/src/wgsl.rs:237` |
| `Plan::Cpu` wraps the proxima-tensor evaluator: `CpuPlan` keeps the program and calls it | `omega/src/backend.rs:619`, `:1347`, `:2187`; evaluator `proxima-tensor/src/cpu/quantized_eval.rs:515` |
| per-format kernels inside that evaluator: `FusedDecodeDot` is now the one `fused_decode_dot` over the format's description; the activation-quantized kernels remain | `proxima-tensor/src/cpu/gemm_dot_quant.rs:1236` (`fused_decode_dot`), `proxima-tensor/src/cpu/gemm_q8_0_act.rs:813` |

Each row is a place where a format or an op is spelled in backend text instead of rendered from the shared pieces. New work does not add a row (`AGENTS.md`, "No bespoke paths").

## 7. Before you change a lowering

1. Which layer expresses it: a `ScalarOp` body, a `Layout`, an `Elementwise` or `Reduce`, or one of the eight fused forms?
2. Which shared piece renders it: `Dialect`, `render::load` or `render::store`? If none exists, build that piece; a per-backend kernel is not an interim.
3. Where does each format come from? A bound tensor or codec, passed as a parameter. Never a name, a constant, or a search for the widest or narrowest.
4. Which incumbent number is the acceptance (llama.cpp, whisper.cpp, sd.cpp)? See [07](./07-comparisons.md).
5. What bespoke code does the change delete? Name it, with a row from the debt map above.
