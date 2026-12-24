# AttnRes Internal Audit 2026-05-01

## Scope

This audit answers four questions:

1. Which AttnRes implementation is actually active in the current detector backbone.
2. How far the current implementation has diverged from the earliest comparable local baseline.
3. What each major modification was trying to fix and what result it produced.
4. Which direction is still technically justified to continue.

## 1. Active Implementation Surface

The currently active AttnRes path in the detector is:

- `engine/backbone/presnet.py`
  - `PResNet_attnres`
  - `AttnResStageWrapper`
  - `AttnResBottleNeck`
- `engine/deim/BlockAttnRes.py`
  - `MemoryState`
  - `MemoryBank`
  - `BlockInputAttnRes`

Important clarification:

- The generic `BlockAttnRes` class in `engine/deim/BlockAttnRes.py` is not the main path used by `PResNet_attnres`.
- The live backbone instantiates `BlockInputAttnRes` inside `AttnResStageWrapper`.

Therefore, any judgment about current AttnRes behavior must prioritize `BlockInputAttnRes` and the wrapper-level memory-bank assembly in `presnet.py`.

## 2. Earliest Comparable Local Baseline

The earliest comparable local reference is the backup snapshot stored before the first recent1 structure change:

- `backups/attnres_baseline_20260429_step1/engine/deim/BlockAttnRes.py`
- `backups/attnres_baseline_20260429_step1/engine/backbone/presnet.py`

That baseline had the following core forward logic:

1. Every history candidate exported one pooled `score_feature` built with plain GAP.
2. `BlockInputAttnRes.forward()` projected each candidate score vector with `score_reduction`, normalized it with `RMSNorm`, then computed a dot product with a static per-block pseudo-query.
3. All candidates, including external stage summaries and the selected local state, were mixed in one flat softmax.
4. `latest-only` returned only the last raw local block state, not a running partial summary.
5. Cross-stage external memory could include all earlier stages, subject only to stage ordering.

In short, the earliest comparable baseline was:

- all eligible external sources
- one selected local state
- one-softmax scoring
- plain GAP score descriptor

## 3. Major Modifications Since That Baseline

### A. Recent1 external candidate restriction

Code change:

- `PResNet_attnres.attnres_external_recent_stages`
- `_allowed_external_source_stage_indices()`
- `_build_external_memory_bank()`

Behavior change:

- Stage2 now keeps only `stage1_output` as external memory.
- Stage3 now keeps only `stage2_output` as external memory.
- This changes candidate eligibility before scoring begins.

Purpose:

- Remove low-value long-range shortcut competition from the external bank.
- Test whether the main failure came from wrong source eligibility rather than weak scoring.

Result:

- This became part of the stronger current one-softmax reference line.
- It is still considered worth keeping.

### B. Local history changed from raw latest block to partial summary semantics

Code change:

- `_make_partial_summary_state()`
- `_select_local_states()`
- `latest-only` now returns a partial summary state instead of the last raw local block.

Behavior change:

- The local branch no longer exposes only the newest raw local block.
- It now exposes the running sum of local block features inside the stage.

Purpose:

- Move the local branch closer to the paper's `partial_block` semantics.
- Avoid reducing the local branch to a trivial most-recent shortcut.

Result:

- This change became part of the current sr1 mainline and remains worth keeping.
- It did not solve the full long-run gap by itself.

### C. Manual recent-stage bias on external candidates

Code change:

- `BlockInputAttnRes._compute_history_logit_biases()`

Behavior change:

- A stage-recency prior is added directly to external-candidate logits before aggregation.

Purpose:

- Force stage3 to prefer `stage2_output` when the learned scorer still over-preferred old shortcut-like sources.

Result:

- The bias is effective, not a no-op.
- It materially increases stage3 preference toward `stage2_output`.
- However, removing the bias improved train AP while hurting validation AP in 30epoch comparison, so bias is not the root fix.

Conclusion:

- Bias is a routing prior and a diagnostic tool.
- It should not be treated as the main structural solution.

### D. Score branch widened from compressed scorer to plain uncompressed scorer

Code change:

- `attnres_score_reduction` moved from heavier compression to `1` on the mainline.

Behavior change:

- Score descriptors no longer lose channel information through coarse slicing before query matching.

Purpose:

- Test whether the previous bottleneck was score compression rather than memory availability.

Result:

- 10epoch plain sr1 smoke: train best `0.083904`, validation `0.081822`.
- 30epoch plain sr1: validation `0.371911`.

Conclusion:

- This was the strongest one-softmax AttnRes branch tested so far.
- It improved over earlier scorer variants, but still did not beat the no-AttnRes 30epoch validation baseline.

### E. Score adapters added on top of the static scorer

Code change:

- `score_feature_adapter`
- `residual_mlp`
- `sigmoid_gate`
- `residual_mlp_gate`

Behavior change:

- The pooled score descriptor can be passed through a residual MLP and/or gate before normalization and query matching.

Purpose:

- Increase scorer capacity without changing the candidate bank.

Result:

- Some short-run variants improved 10epoch smoke.
- They did not become the strongest long-run branch.

Conclusion:

- More scorer capacity alone did not close the real structural gap.

### F. Two-phase merge added to `BlockInputAttnRes`

Code change:

- `_prepare_two_phase_history()`
- `_aggregate_two_phase_history()`
- `forward()` now supports first aggregating external candidates, then sequentially merging local partial summaries.

Behavior change:

- The live scorer is no longer forced to flatten all candidates into a single softmax.
- It can now separate inter-block external aggregation and intra-block online merge.

Purpose:

- Move the control flow closer to the paper's two-phase computation and online softmax merge.

Result:

- 10epoch two-phase no-bias smoke raised train fit.
- But 10epoch validation weakened, and 30epoch validation dropped to `0.339476` with bias `1.2`.

Conclusion:

- Under current `latest-only`, two-phase aligns with the paper structurally but does not improve long-run detection generalization.
- It is not the current mainline.

### G. Score descriptor ablations beyond plain GAP

Implemented so far:

- `gap`
- `avgmax`
- `saliency_pool`

Observed result for `avgmax`:

- 10epoch train best `0.078849`
- validation `0.071354`

Conclusion:

- `avgmax` is stable and slightly better than the no-AttnRes 10epoch slice.
- But it is weaker than plain `gap` sr1.
- Swapping one global pooling descriptor for another is not enough.

Observed result for `saliency_pool`:

- 10epoch train best `0.089771`
- validation `0.085799`
- 30epoch train best `0.215401`
- 30epoch validation `0.223074`

Conclusion:

- `saliency_pool` is the first score-expression variant that clearly beats the plain `gap` sr1 short-run reference under the same recent1 + partial-summary + `score_reduction=1` structure.
- But that short-run gain collapses in the fair 30epoch continuation, where it falls far below plain `sr1` and no-AttnRes.
- Therefore this exact descriptor should be treated as a short-run positive but a long-run rejection, not as a promotable mainline fix.

### H. External-memory granularity changed from stage output to stage partial summary export

Code change:

- `PResNet_attnres.attnres_external_memory_granularity`
- `AttnResStageWrapper.last_external_export_state`
- `AttnResStageWrapper._build_external_export_state()`
- `PResNet_attnres._collect_stage_external_memory_source()`

Behavior change:

- External memory no longer has to export only whole-stage outputs.
- For wrapped AttnRes stages, the current implementation can export a stage-level partial-summary state instead.
- In the current recent1 setup this means stage3 reads `stage2_partial_block5` instead of `stage2_output`.

Purpose:

- Test the second core mismatch identified in the audit: external memory is too coarse because it is built from stage outputs rather than something closer to the paper's block-summary semantics.

Result:

- 10epoch train best `0.082023`
- 10epoch validation `0.087014`
- 30epoch train best `0.218488`
- 30epoch validation `0.222442`

Conclusion:

- This is the first external-memory-granularity change that improves short-run validation over plain `sr1`.
- But the fair 30epoch continuation still fails badly, so a single stage-level partial-summary export is not enough.
- The next structurally meaningful granularity step, if revisited, should move closer to real block-level exported summaries rather than another stage-level summary surrogate.

## 4. Current Forward Logic Versus the Earliest Baseline

Relative to the earliest comparable baseline, the current active one-softmax sr1 path differs in five concrete ways:

1. External candidates are restricted to the most recent eligible stage rather than all earlier stages.
2. `latest-only` now means local partial summary, not the last raw local block.
3. External candidates may receive an explicit recency logit prior.
4. Score descriptors are configurable instead of hard-coded plain GAP.
5. A two-phase scorer path exists in code, even though it is not the preferred mainline.

What has not changed fundamentally:

1. The query is still a static learned per-block pseudo-query.
2. The active detector backbone still scores pooled descriptors, not full token-wise or spatially aligned sequences.
3. External memory is still stage-level adapted output, not a true paper-style block representation.

## 5. Comparison Against the Paper and Official README

### Paper / README core semantics

The paper and official README describe Block AttnRes as:

- completed block representations + current `partial_block`
- content-dependent attention via static pseudo-query
- two-phase computation for inter-block and intra-block merging
- online softmax merge

### Main mismatches in the current detector adaptation

1. External memory granularity

- Paper: block representations
- Current code: stage outputs passed through adapter layers

2. Local branch semantics

- Paper: evolving `partial_block`
- Current code: partial summary now exists, but under `latest-only` only one local summary is exposed to the scorer at a time

3. Score descriptor formulation

- Paper: the representation itself acts as the hidden vector
- Current code: score branch pools the feature map into one C-dimensional descriptor before query matching

4. Two-phase utilization

- Paper: two-phase is central to efficient block computation
- Current code: two-phase exists, but with only one local partial summary it is under-exercised

## 6. Comparison Against Other Referenced Directions

### DenseFormer

Useful similarity:

- It motivates restricting or biasing toward recent valid states rather than exposing a fully dense bank immediately.

Useful difference:

- DenseFormer uses learnable dense mixing over history, not just candidate elimination plus one query scorer.

### ANCRe

Useful similarity:

- It supports the idea that connection topology itself can hurt or help convergence.

Useful difference:

- The current detector adaptation still relies on hand-designed eligibility rules, not adaptive reassignment.

### MUDDFormer

Useful similarity:

- It reinforces that residual connectivity may need dynamic conditioning.

Useful difference:

- Its machinery is much heavier than what should be tried first in the current detector branch.

## 7. Best Current Technical Judgment

### What is already working well enough to keep

1. Recent1 external access.
2. Partial-summary local history semantics.
3. Uncompressed scorer (`score_reduction=1`).

### What should not be treated as the new mainline

1. Manual bias as a long-run cure.
2. Two-phase under current `latest-only`.
3. Purely global descriptor swaps such as the first `avgmax` attempt.

### Most likely remaining bottlenecks

1. External memory is still too coarse semantically because it is stage-level, not block-level.
2. Score descriptors still collapse spatial evidence too aggressively before query matching.

## 8. Current Execution Decision

Current decision:

- Do not continue with `saliency_pool` as the next mainline branch.
- Treat the completed 30epoch result as evidence that spatially selective score descriptors can improve early routing signal while still harming long-run optimization in the current formulation.
- Do not continue with the first `stage_partial_summary` external export as the next mainline branch either.
- Treat it as evidence that external-memory granularity matters, but that the stage-level surrogate used here is still too coarse or optimization-fragile for long-run gains.

Reason:

- `avgmax` failed to beat plain `gap`, so another purely global descriptor is unlikely to be the main fix.
- A spatially selective descriptor is a more defensible next step because it changes what the scorer sees without changing candidate eligibility or pseudo-query dimensionality.

Current execution status:

- The 10epoch `saliency_pool` smoke has completed with:
  - train best `0.089771`
  - validation `0.085799`
- Output root:
  - `outputs/attnres_recent1_saliencypool_sr1_10epoch`
- Next execution step:
  - promote `saliency_pool` to a fair 30epoch comparison against the plain `gap` sr1 branch

This is no longer the justified continuation. The next move should either redesign score-expression in a way that is less optimization-fragile, or revisit external-memory granularity with a more faithful block-level export instead of a single stage-level partial-summary snapshot.