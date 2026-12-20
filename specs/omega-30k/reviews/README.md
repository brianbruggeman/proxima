# PROXIMAOMEGA-88 · Ask review

**Revision 8 resolves the six planning issues below.** [SPEC.md](../SPEC.md) defines the contract. [TASKS.md](../TASKS.md) assigns implementation and verification. The [sixth](ask-r6.judge.json) and [seventh](ask-r7.judge.json) reports remain unchanged, as do the first five.

| Revision 7 issue | Revision 8 disposition |
|---|---|
| 1. Owner variants | All seven map to C14. The regenerated scan has 729 keys, C14 75, C11 29 and 67 exclusions. The extra exclusion is the numeric Codec re-export found in R7. |
| 2. Search failures | O4 accepts empty searches and rejects errors. Pattern B counts 2,451 non-tier tokens. The supplemental check finds 97 cfg! or cfg_attr lines after allowing the no_std attribute. |
| 3. Driver selection | O3 enables leaf-cuda and leaf-hip on Versailles. S1 uses the base driver feature until S27 renames it. |
| 4. Consumer coverage | [check-rewrites.awk](../check-rewrites.awk) validates the exact base key set. Synthetic many-to-one mappings passed. Missing, duplicate and unknown entries failed. |
| 5. API size | O4 includes the bidirectional API check. The [inventory](../surface-tip.txt) projects exactly 200 items. S28 must verify the actual declarations. |
| 6. Performance | [O5-compare.sh](../O5-compare.sh) checks 48 distinct keys and both time metrics. Synthetic tests covered all nine status transitions. Missing evidence blocks acceptance. |

R7 also identified missing request and execution inputs. Sections 3 and 4 now preserve layout, wavefront scheduling, placement offsets, overlap work and per-step capture. D4 requires sequential measurements with stable tie handling. S8 retains the owner API.

This review covers the plan and its checks. The generated tip rewrite table, compiled public API, capability runs and hardware timings remain evidence for the implementation slices.

## Historical review of revision 7

**Revision 7 verdict: NO.** The base scan reproduces exactly, yet it excludes seven real device-owner operations. The acceptance checks also reject a clean tree and can miss a change to the public API.

Reviewed against code at `86351f7bc` and [SPEC.md](../SPEC.md) with SHA-256 `6c746208781f9b228614daf8c11a63fcd335c48b4ac868f7bfe9063e1a192480`. This is an independent review of the planning draft. No builds or model runs were needed to reproduce these findings.

### What changed across the five reports

| Report | Findings | What to carry forward |
|---|---:|---|
| [R1](ask-r1.judge.json) | 18 | Keep the cache hit and CoreML oracle checks in D14 and D15 through deletion. |
| [R2](ask-r2.judge.json) | 14 | The five scans now include brace imports and method calls. The owner example below shows why the receiver still matters. |
| [R3](ask-r3.judge.json) | 10 | D7 specifies failure and drain behavior. D13 schedules the missing performance baselines. Both still need execution evidence. |
| [R4](ask-r4.judge.json) | 10 | D11 and D12 identify the synchronous caller and the CUDA-only build that must compile. |
| [R5](ask-r5.judge.json) | 10 | D1–D10 track all ten findings. Pattern C now gives two matches and the surface lists `Config::targets`. D1, D2, D8 and D10 still have the gaps below. |

The 62 findings overlap. A D entry records a requirement for a slice. It does not establish that the slice passed.

### Changes requested on revision 7

1. **Restore the seven C14 mappings (§2, D10).** [scan.sh](../scan.sh#L124) excludes every `Command::` before reaching C14. [cuda_async.rs](../../../proxima-model-interop/src/cuda_async.rs#L16) imports Omega's enum and matches all seven variants at lines 203–215. [device_owner.rs](../../../omega/src/device_owner.rs#L465) defines them. Put the following tab-separated rule before the exclusion and regenerate [paths-base.txt](../paths-base.txt).

   ```text
   C14	^Command::(Register|Step|Retire|Snapshot|ReleaseNames|ReleaseRanges|Shutdown)$
   ```

   With only this change, expect C14 to rise from 68 to 75 and exclusions to fall from 72 to 65. Keep `Command::new` excluded. Require all seven mappings even when `UNMAPPED=0`.

2. **Accept clean searches and reject errors (§6 O4, D1).** The three base counts reproduce at 3,388, 2,239 and 2. Under Bash with `pipefail`, both probes below print zero. The first exits 1 and the second exits 128 on this host.

   ```sh
   git grep -nE 'a^' -- omega/src/lib.rs | wc -l
   git grep -nE '[' -- omega/src/lib.rs | wc -l
   ```

   Handle each grep's status before counting. Accept 1 as an empty result, count matches on 0 and propagate errors above 1. Check Pattern B per feature token. Its line filter drops the forbidden feature alongside `std` at [lib.rs:142](../../../omega/src/lib.rs#L142). Pattern A catches that particular `cfg(all` today. Test B separately with mixed gates.

3. **Enable the driver in the Versailles command (§6 O3, D2).** The command requests `cuda` with defaults disabled. [Cargo.toml](../../../omega/Cargo.toml#L215) makes that the alloc-only emitter. D2 preserves it and gives the driver a distinct name. Use `cuda-driver` until S2 chooses the tip spelling, then update O3 and the gate rows together. Require 16 CUDA cells run and 3 HIP cells listed separately.

4. **Count base rewrites separately from tip names (§6 O6, D8).** The scanner deduplicates names with `sort -u`. Two old calls can legitimately share one replacement. Require exactly one disposition per base key (729), with explicit reasons for exclusions and prefix records. Compile the rewrites and require zero unmapped tip entries. Test a two-to-one merge and a missing base key. Only the latter should fail.

5. **Make the surface check binding (§6 O7).** The [card](../PROXIMAOMEGA-88.card.md) expects six results. Section 6 adds O7 and counts a hand-maintained inventory. The inventory reproduces at 179 items plus four proposed capability items. A new public function can leave that file unchanged. Fold O7 into O4 to keep six results. Compare actual tip declarations against the inventory with the same scope for both, then enforce the item, module and re-export limits. An unlisted public function must fail even below 200.

6. **Complete the performance decision table (§6 O5, D13).** Of nine base/tip status pairs, four lack a decision. Those are parity failure followed by no attempt and all three outcomes after an unattempted base. Require a rerun for missing evidence before declaring a comparison green. Specify the units and reducer for `value` and keep prefill and decode separate. Check 48 distinct host/model/KV/prompt keys so a duplicate cannot hide a missing row.
