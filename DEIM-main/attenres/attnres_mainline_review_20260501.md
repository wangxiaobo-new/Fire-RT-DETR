# AttnRes Mainline Review 2026-05-01

## Current Comparison

| Branch | Budget | Train best AP | Train final AP | Validation AP | Params / FLOPs | Current decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| No AttnRes baseline | 10epoch slice | 0.067994 | 0.067247 | n/a | 45.85M / 93.46 GFLOPs | Short-run baseline reference |
| No AttnRes baseline | 30epoch slice | 0.380453 | 0.380453 | 0.386657 | 45.85M / 93.46 GFLOPs | Current long-run strongest branch |
| AttnRes short-run best | 10epoch | 0.080458 | 0.080458 | 0.078598 | 49.46M / 110.72 GFLOPs | Strongest short-run signal only |
| AttnRes long-run stable | 30epoch | 0.357734 | 0.344485 | 0.368376 | 48.47M / 110.68 GFLOPs | Best current AttnRes long-run branch, but still below no-AttnRes |
| AttnRes mainline sr1 smoke | 10epoch | 0.083904 | 0.083904 | 0.081822 | 48.48M / 110.68 GFLOPs | New mainline candidate after removing score compression |
| AttnRes mainline sr1 | 30epoch | 0.347707 | 0.347707 | 0.371911 | 48.48M / 110.68 GFLOPs | Better short-run than sr4, but still below no-AttnRes long-run baseline |
| AttnRes mainline sr1 no-bias | 30epoch | 0.360045 | 0.358983 | 0.356765 | 48.48M / 110.68 GFLOPs | Removing manual bias improved train AP but hurt final validation AP |
| AttnRes avgmax score feature | 10epoch | 0.078849 | 0.078849 | 0.071354 | 48.48M / 110.70 GFLOPs | Rejected: weaker than plain sr1 smoke on both train-best and validation |
| AttnRes saliency_pool score feature | 10epoch | 0.089771 | 0.089771 | 0.085799 | 48.48M / 110.68 GFLOPs | New strongest short-run AttnRes branch; promote to fair 30epoch follow-up |
| AttnRes saliency_pool score feature | 30epoch | 0.215401 | 0.215401 | 0.223074 | 48.48M / 110.68 GFLOPs | Rejected: short-run gain did not transfer; long-run result is far below plain sr1 and no-AttnRes |
| AttnRes external partial-summary memory | 10epoch | 0.082023 | 0.082023 | 0.087014 | 48.48M / 110.68 GFLOPs | Strongest structural short-run follow-up in the external-memory direction |
| AttnRes external partial-summary memory | 30epoch | 0.218488 | 0.218469 | 0.222442 | 48.48M / 110.68 GFLOPs | Rejected: stage-level partial-summary export improves early signal but still fails badly at long horizon |
| AttnRes two-phase sr1 no-bias | 10epoch | 0.092304 | 0.092304 | 0.072206 | 48.48M / 110.68 GFLOPs | Higher train fit, but weaker short-run validation under no-bias |
| AttnRes two-phase sr1 bias1.2 | 10epoch | 0.092028 | 0.092028 | 0.080111 | 48.48M / 110.68 GFLOPs | Nearly matches old biased sr1 validation, but does not beat it |
| AttnRes two-phase sr1 bias1.2 | 30epoch | 0.353009 | 0.353009 | 0.339476 | 48.48M / 110.68 GFLOPs | Rejected: long-run validation clearly worse than one-softmax sr1 |

## File Anchors

- No-AttnRes 30epoch validation: outputs/attnres_campaign_20260428_fullcycle/long_baseline_no_attnres/validation_summary_epoch29.json
- No-AttnRes training log: outputs/attnres_campaign_20260428_fullcycle/long_baseline_no_attnres/log.txt
- AttnRes 10epoch short-run best: outputs/attnres_recent1_partialsummary_sr4_resmlpgate_10epoch/iteration_result.json
- AttnRes 30epoch stable branch: outputs/attnres_recent1_partialsummary_sr4_30epoch/iteration_result.json

## Interpretation

1. The paper-aligned memory changes that remain worth keeping are recent1 external access plus partial-summary local history.
2. The current blocker is not history availability; it is score-branch information usage.
3. The current `score_reduction` setting is an engineering compression knob, not the core paper mechanism.
4. Because the long-run no-AttnRes baseline is still better than every tested AttnRes branch, the next mainline step should remove score compression before adding more scorer complexity.

## Mainline Decision

- Main branch default is now `PResNet_attnres.attnres_score_reduction: 1`.
- Do not keep `residual_mlp_gate` as the default scorer path.
- First verify the plain uncompressed scorer before adding new adapters.

## Step 1 Result

The `score_reduction=1` 10epoch smoke has been completed.

- output: `outputs/attnres_recent1_partialsummary_sr1_10epoch`
- train best AP: `0.083904`
- validation AP: `0.081822`

This beats both:

- the no-AttnRes 10epoch training-slice reference `0.067994`
- the previous 10epoch `sr4 + residual_mlp_gate` short-run best `0.078598` on validation

Short-run evidence therefore supports keeping the mainline on the plain uncompressed scorer before adding more scorer complexity.

## Next Experiment Plan

### Goal

Verify whether `recent1 + partial summary + score_reduction=1` can outperform the no-AttnRes baseline without extra scorer adapters.

### Step 1

Run a 10epoch smoke with:

- `PResNet_attnres.attnres_stages=[2,3]`
- `PResNet_attnres.attnres_cross_stage_memory=True`
- `PResNet_attnres.attnres_local_history_mode=latest-only`
- `PResNet_attnres.attnres_external_recent_stages=1`
- `PResNet_attnres.attnres_score_reduction=1`
- no `score_feature_adapter`

Success criterion:

- short-run validation or train-best signal should at least beat the no-AttnRes 10epoch slice reference of `0.067994`.

### Step 2

Step 1 has passed. The fair 30epoch comparison has also been completed.

Success criterion:

- validation AP should beat `0.386657` from `long_baseline_no_attnres/checkpoint0029.pth`.

Observed result:

- `outputs/attnres_recent1_partialsummary_sr1_30epoch`
- train best AP: `0.347707`
- validation AP: `0.371911`

Conclusion:

- removing score compression improved the AttnRes mainline relative to the previous `sr4` 30epoch branch
- but it still did not beat the no-AttnRes 30epoch validation baseline `0.386657`
- therefore the branch should not be promoted to 150epoch full-cycle training yet

Follow-up no-bias retest:

- `outputs/attnres_recent1_partialsummary_sr1_nobias_30epoch`
- train best AP: `0.360045`
- train final AP: `0.358983`
- validation AP: `0.356765`

Interpretation:

- the previous `1.2` recent-stage bias was indeed active in the recent1 runner, but removing it did not improve the 30epoch validation result
- the no-bias branch learned a more balanced stage3 weighting, but the final validation AP dropped relative to the biased `sr1` run
- therefore `manual bias` should not remain the next primary tuning direction; the larger structural gap is elsewhere

Avgmax score-feature retest:

- `outputs/attnres_recent1_avgmax_sr1_10epoch`
- train best AP: `0.078849`
- validation AP: `0.071354`

Interpretation:

- replacing plain GAP with the first `avgmax` descriptor kept training stable and still beat the no-AttnRes 10epoch slice reference `0.067994`
- but it underperformed the plain `sr1` smoke on both train best AP `0.083904` and validation AP `0.081822`
- therefore simple global `avg+max` fusion should remain an ablation option, not the new mainline default

Saliency-pool score-feature retest:

- `outputs/attnres_recent1_saliencypool_sr1_10epoch`
- train best AP: `0.089771`
- validation AP: `0.085799`

Interpretation:

- replacing plain GAP with the first spatially selective `saliency_pool` descriptor improved over both the no-AttnRes 10epoch slice `0.067994` and the plain `sr1` smoke validation `0.081822`
- this is the first score-expression follow-up that clearly beats the current plain `gap` short-run reference under the same recent1 + partial-summary + `score_reduction=1` structure
- however, the fair 30epoch continuation to `outputs/attnres_recent1_saliencypool_sr1_10epoch` finished at train best `0.215401` and validation `0.223074`, far below plain `sr1` 30epoch `0.371911` and the no-AttnRes baseline `0.386657`
- therefore the short-run gain did not transfer to long-run generalization, and `saliency_pool` should remain a rejected ablation rather than the next mainline branch

External partial-summary memory follow-up:

- `outputs/attnres_recent1_externalpartial_sr1_10epoch`
- 10epoch train best AP: `0.082023`
- 10epoch validation AP: `0.087014`
- 30epoch train best AP: `0.218488`
- 30epoch validation AP: `0.222442`

Interpretation:

- replacing stage-level external `stage_output` with the first `stage_partial_summary` export gave a real short-run lift over plain `sr1` validation `0.081822`
- this supports the diagnosis that external-memory granularity is a real mismatch surface, not a random side branch
- however, the fair 30epoch continuation still collapsed far below plain `sr1` `0.371911` and no-AttnRes `0.386657`
- therefore this first stage-level partial-summary export should also be treated as a rejected long-run branch, even though the direction it probes remains structurally relevant

Bias effect evidence:

- with bias, stage3 external `stage2_output` average softmax weight was `0.579985`; without bias it dropped to `0.494190`
- with bias, stage3 external average raw logit mean was `0.417158`; without bias it dropped to `0.134728`
- this proves the external recent-stage bias was not a no-op: it materially increased the scorer preference toward the external stage2 summary
- however, that preference boost still did not close the final no-AttnRes validation gap, so the main bottleneck is not just whether bias exists

Two-phase follow-up evidence:

- under the first two-phase implementation, the no-bias 10epoch smoke raised train best AP to `0.092304`, but validation AP fell to `0.072206`
- restoring `bias=1.2` on the same two-phase path recovered short-run validation to `0.080111`, close to but still below the old one-softmax sr1 smoke `0.081822`
- the fair 30epoch run with `bias=1.2` then dropped to validation AP `0.339476`, which is well below the old one-softmax sr1 30epoch result `0.371911`
- this means the current two-phase implementation is not yet a better mainline under `latest-only`; it changes routing, but does not improve long-run generalization

### Step 3

Only after `score_reduction=1` plain scorer is evaluated should any lightweight scorer refinement be reconsidered.

Priority order if follow-up is still needed:

1. Plain scorer, no compression, no adapter.
2. Plain scorer plus light gate only.
3. Avoid returning to heavier residual MLP adapters unless plain scorer already closes most of the gap.

## Implementation Audit After 30epoch Failure

The current vision adaptation still contains several mechanisms that are not part of the core Block AttnRes idea and are likely contributing noise or mismatch.

1. Stage-level external memory restriction is an added heuristic, not the paper default.
	- Code: `PResNet_attnres._allowed_external_source_stage_indices()` limits external candidates to the most recent prior stages.
	- Paper intent: Block AttnRes attends over all previous block summaries, then uses block partitioning for efficiency.
	- Risk: the current branch keeps only one external stage candidate, which may over-prune useful long-range selection.

2. Manual external recent-stage bias is not part of the paper selection rule.
	- Code: `BlockInputAttnRes._compute_history_logit_biases()` adds an explicit stage-recency logit bias.
	- Paper intent: selection is content-dependent via attention weights, not hand-shaped by a recency prior.
	- Risk: this can mask whether the scorer itself learned the correct routing.
	- Current evidence: removing the bias did not recover the no-AttnRes gap, so bias is not the main long-run bottleneck.

3. External memory is built from projected stage outputs rather than pure block summaries.
	- Code: `PResNet_attnres._build_external_memory_bank()` converts whole prior-stage outputs with `ConvNormLayer` adapters before storing them.
	- Paper intent: Block AttnRes stores block representations and partial block sums, not stage-level conv+BN adapted tensors.
	- Risk: adapter-induced distribution shifts can make the memory bank harder to compare against local partial summaries.
	- Current decision: keep this adapter for now because the current cross-stage path needs channel alignment from source stage output space to target stage input space.

4. Vision score features are globally pooled, which is much more aggressive than the paper’s hidden-state formulation.
	- Code: `AttnResStageWrapper._make_history_state()` and `_make_partial_summary_state()` use global average pooling to build the score vector.
	- Paper intent: the block representation itself is the hidden vector; no extra spatial collapse is needed in the original sequence setting.
	- Risk: content-dependent selection may be too lossy after global pooling, especially for detection.
	- New evidence: a first `avgmax` pooled descriptor improved over the no-AttnRes short-run slice but still fell below the old plain `gap` sr1 smoke, so merely swapping one global descriptor for another is not sufficient.

5. The current implementation mixes external summaries and local partial summaries in one simple softmax, instead of the paper’s explicit two-phase merge.
	- Code: `BlockInputAttnRes.forward()` directly stacks all candidate logits and applies one softmax.
	- Paper intent: Algorithm 1 separates inter-block attention and sequential intra-block partial-sum updates, then merges them with online softmax.
	- Risk: the current approximation may miss the intended balance between inter-block and intra-block contributions.
	- Update: a first two-phase merge implementation has now been added in `BlockInputAttnRes`, with external candidates aggregated first and local partial summaries merged sequentially.
	- Current scope: under the mainline `latest-only` setting there is only one local partial summary, so this refactor mainly aligns the control flow with the paper and prepares the path for fuller intra-block behavior.
	- Current result: the first `latest-only` two-phase branch is not a long-run improvement yet; the 30epoch validation AP fell to `0.339476`.

## Recommended Next Fix Order

1. Keep the one-softmax `sr1` branch as the current stronger reference; do not promote the first `latest-only` two-phase branch.
2. If two-phase is revisited, pair it with richer intra-block history than the current single local partial summary; otherwise the paper-style control flow is only partially exercised.
3. Revisit whether external memory should remain stage-level, or be redefined closer to true block summaries, but keep the current adapter until a replacement preserves cross-stage compatibility.
4. Do not promote `saliency_pool`; its 30epoch result is decisively worse than both plain `sr1` and no-AttnRes.
5. Do not promote the first `stage_partial_summary` external-memory export either; it confirms the importance of external-memory granularity, but this stage-level formulation still fails long-run.
6. If external-memory work continues, the next candidate should move closer to true block-level exported summaries rather than a single stage-level partial-summary snapshot.