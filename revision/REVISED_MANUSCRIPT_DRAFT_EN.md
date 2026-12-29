# Revised Manuscript Text Draft (English) — for resubmission

> Date: 2026-12-29
> Basis: `revision/METHOD_SPEC.md`, `revision/PDF_CLAIM_AUDIT.md`, `revision/paper_v2_results.csv`,
> `revision/clean_test_report.md`, `revision/benchmark_speed_fp32.json`/`_fp16.json`.
> All numbers are traceable to `experiments/runs/<run_id>/{result.json,eval_val.json,eval_test.json}`.
> **Authors must choose the final contribution framing before using [FRAMING DECISION] blocks**
> (see §0); do not reintroduce old leaked numbers (0.573–0.606 mAP, AP50 0.937, F1 0.914, 58%/26%).

## 0. Contribution-framing decision (required before resubmission)

Clean, grouped evaluation (clean_split_v2) shows:
- The original channel-gated DHF provides no independent gain once CoordAtt and the extra
  concatenated channels are controlled (`DHF without CoordAtt`: val 0.2680 vs base 3-seed
  0.2691; `CoordAtt-only`: val 0.2986, single seed).
- AttnRes-style replacements (v1/v2) did not yield a net gain; P0 diagnostics show their
  depth-attention weights collapse to near-uniform (normalized entropy ≈1.0000, max α≈1/T).
- DCCA gives the most consistent benefit (r=0.30: val 0.2996±0.0073, test 0.2777±0.0196,
  vs base val 0.2691±0.0026, test 0.2428±0.0299); MAL γ=0.5 improves val AP but not test AP
  consistently (test 0.2589 vs 0.2639 for γ=2.0) and lowers test AR100.
- Old submitted numbers were inflated by data leakage and mixed evaluation artifacts.

**Option A (recommended, honest):** reframe the paper around leakage-free evaluation +
DCCA frequency enhancement (and a careful MAL trade-off study); present DHF/AttnRes as a
controlled negative analysis or move them to an appendix. **Option B:** retain the three-module
story only if the authors can provide a new, independently validated positive DHF/AttnRes
component on unseen data (none currently exists in our experiments).

The sections below use neutral wording and mark statements that must match Option A/B.

## 1. Abstract (skeleton with verified facts; replace [FRAMING] accordingly)

> Reliable fire detection requires both accurate localization and an evaluation protocol
> free from train/test contamination. We revisit an improved RT-DETR-style fire detector
> on a group-aware, deduplicated split (train: 593 original groups / 1,611 images;
> validation: 74 original images, 98 instances; test: 74 original images, 87 instances;
> zero cross-split source groups or exact duplicates). Under a unified protocol
> (ResNet-50 from scratch, 512×512 input, 150 epochs, FP32), the baseline achieves
> 0.2691±0.0026 val AP and 0.2428±0.0299 test AP (3 seeds). A DCT-based spatial
> interaction module (DCCA) consistently improves AP50 (val 0.6153±0.0032 vs
> 0.5703±0.0296) and overall AP (val 0.2856±0.0169 for r=0.20; 0.2996±0.0073 for r=0.30;
> test 0.2754±0.0126 / 0.2777±0.0196), whereas controlled experiments show that the
> original history-fusion branch mainly derives its apparent gain from Coordinate
> Attention and extra concatenated channels rather than history aggregation itself
> (DHF without CoordAtt: val 0.2680 vs base 0.2691). [FRAMING: either present the
> negative-result analysis or replace with a validated positive DHF mechanism.]
> We further provide a standardized evaluation protocol (all-images-v2 precision/recall/F1,
> explicit AR50 definition, 512×512 FPS benchmark) and release reproducible configurations.

## 2. Dataset and protocol (replaces old 4.1–4.2 claims)

- Images are 512×512; splits are built by `scripts/build_clean_split.py` (grouping by source
  filename stem after appending augmentation suffix removal, md5 exact dedup, 8×8 pHash64
  Hamming≤4 merge, source-stratified 8:1:1 split, seed 42). Statistics are in Table 1.
- Training: `pretrained=False`, ResNet-50 backbone with frozen BN statistics
  (`freeze_norm=True`), all floating-point parameters trainable (explicit uniform `freeze:`
  block), AdamW base lr 2e-4 (backbone non-norm 2e-4, norm 1e-4), weight decay 1e-4,
  flat-cosine schedule (warmup_iter 8000, flat_epoch 140, no_aug_epoch 20), batch size 8,
  150 epochs, EMA decay 0.9999, **FP32** (the `--use-amp` flag was not passed; effective
  scaler disabled).
- Augmentation actually configured in paper_v2 YAML: `RandomPhotometricDistort(p=0.1)` +
  resize to 512×512 + box conversion; the old manuscript's “random horizontal flipping,
  color jittering, Mosaic” must be corrected to match the configuration (verify policy
  collate behavior if claiming Mosaic).
- Model selection uses validation AP only; the test split is evaluated once after model
  selection. No test-based checkpoint selection was performed in code (`det_solver.py`
  evaluates `val_dataloader`).

Table 1. Clean split statistics (original images; augmented copies only in train).

| Split | Groups | Images | Original | Augmented | Instances | Negative images |
|---|---:|---:|---:|---:|---:|---:|
| Train | 593 | 1,611 | 593 | 1,018 | 2,343 | 84 |
| Val | 74 | 74 | 74 | 0 | 98 | 15 |
| Test | 74 | 74 | 74 | 0 | 87 | 11 |

## 3. Evaluation definitions (replace old inconsistent metric section)

- COCO bbox metrics with pycocotools (AP, AP50, AP75, APs/APm/APl, AR@1/10/100,
  ARs/ARm/ARl; maxDets=100).
- **AR50** is explicitly defined as COCO Average Recall at IoU=0.50 with maxDets=100
  (single-threshold `iouThrs=[0.5]`, stats[8]); it is not a free-standing quantity that can
  violate AP50 ≤ AR50.
- Precision/Recall/F1 are computed with per-image greedy matching over **all** images
  (including negative images) — `all-images-v2` — at a stated confidence threshold; old
  values from the previous PRF implementation (which skipped zero-GT images) are stored under
  `prf_legacy_before_all_images_fix` and must not be cited. Report both a fixed threshold and
  the best-F1 threshold; do not transfer the old 0.73 threshold without recalibration.
- Efficiency protocol: RTX 5070, 512×512, batch=1, FP32 and FP16 autocast, warmup 50,
  timed 200 iterations with `cuda.synchronize`, pure forward (no preprocessing/postprocessing/NMS);
  Params/FLOPs/peak memory/FPS are recorded in `revision/benchmark_speed_{fp32,fp16}.json`.

## 4. Method (verified implementation; replaces incomplete formulas)

### 4.1 DCCA (DCT-based spatial interaction)

For each channel independently, 2D orthonormal DCT-II (H×W):
`F(u,v) = α_H(u) α_W(v) Σ_{x=0}^{H-1} Σ_{y=0}^{W-1} f(x,y) cos(π(2x+1)u/(2H)) cos(π(2y+1)v/(2W))`,
with `α_N(0)=√(1/N)`, `α_N(k)=√(2/N)` (k>0). Mask
`M(u,v)=0` if `u<⌊r_h H⌋ and v<⌊r_w W⌋`, else 1 (default `r_h=r_w=0.20`; C3 and C4 use
the same ratio; ratio sensitivity r=0.10/0.20/0.30 reported). Inverse:
`f_HF(x,y)=Σ_{u=0}^{H-1}Σ_{v=0}^{W-1} α_H(u)α_W(v) M(u,v)F(u,v) cos(π(2x+1)u/(2H)) cos(π(2y+1)v/(2W))`.
Then `X_c = Conv_{2×(3×3)+LeakyReLU(0.1)}( X ⊙ IDCT(M⊙DCT(X)) )`;
`ChannelAttn = SCSAPlug PCSA` (7×7 avg pool → 1×1 → GroupNorm(1) → 1×1 Q/K/V →
spatial-token softmax → 1×1 projection → nearest upsample);
`Y = X + α_c X_c + β_c ChannelAttn(X_c)`, where α_c and β_c are learnable scalars
initialized to 0.5 and trained with AdamW (no sum-to-one constraint). The grayscale DCT
examples in the old Fig. 6 are illustrative only; the module operates per channel on
intermediate feature maps.

### 4.2 MAL (quality-modified classification loss)

For matched positives (`y=1`, `q=IoU`): `L = −q^γ log p − (1−q^γ) log(1−p)`.
For background (`y=0`): `L = −p_detach^γ log(1−p)`.
With logit `z` and `p=σ(z)`, the positive gradient is `∂L/∂z = p − q^γ`; since `0<q<1`,
`γ>1` lowers the target for low-quality matches; the negative gradient is
`∝ p^{γ+1}(1−p)`, suppressing easy-background gradients. The balancing α is removed from
MAL (config `alpha` affects only matcher/VFL fields), but γ is a new hyper-parameter and
must be reported transparently (default γ=2.0; sweep γ∈{0.5,1,1.5,2,2.5,3};
3-seed γ=0.5 val 0.2935±0.0023 vs γ=2.0 val 0.2799±0.0114, but test 0.2589±0.0122 vs
0.2639±0.0133 and AR100 0.5410 vs 0.6046 — do not overclaim).

### 4.3 History fusion (must be renamed; not temporal)

The original module operates **within each residual stage across depth/blocks**, on a
single image; it is not a video/temporal model. Do not use “current frame/history frame/time
step/temporal attention”. Factual settings for the original `conv` variant: memory slices =
last 25% channels of each `branch2b` output (`C_m=64/128`), stage 4/5 (7 fusion modules),
all previous block slices as candidates (no fixed window, no detach), GAP→LayerNorm→2-layer
MLP (compression 8, min 16)→sigmoid channel gate→residual `(1+α)⊙`→1×1 conv→ReLU; concat
adds C_m channels (+~1.17M parameters) and optionally CoordAtt. Controls show no reliable
independent contribution of history aggregation itself; the AttnRes v1/v2 pilots also failed
to improve over controls (details in `revision/ATTNRES_DESIGN_AUDIT.md`). [FRAMING: present
as controlled negative finding or replace by a validated new mechanism.]

## 5. Results (new tables; COCO metrics, 3-seed mean±std where available)

Table 2. Ablation/controls on clean_split_v2 (val-selected; test one-shot; COCO AP/AP50/AP75).

| Configuration | Seeds | Val AP | Test AP | Test AP50 | Test AP75 |
|---|---:|---|---|---|---|
| Baseline | 3 | 0.2691±0.0026 | 0.2428±0.0299 | 0.5471±0.0195 | 0.2005±0.0417 |
| + DCCA (r=0.20) | 3 | 0.2856±0.0169 | 0.2754±0.0126 | 0.6014±0.0122 | 0.2276±0.0313 |
| + DCCA (r=0.30) | 3 | 0.2996±0.0073 | 0.2777±0.0196 | 0.5892±0.0208 | 0.2406±0.0252 |
| + MAL (γ=0.5) | 3 | 0.2935±0.0023 | 0.2589±0.0122 | 0.6073±0.0220 | 0.1819±0.0185 |
| + MAL (γ=2.0) | 3 | 0.2799±0.0114 | 0.2639±0.0133 | 0.5831±0.0366 | 0.2064±0.0199 |
| + DHF (old, no CoordAtt) | 1 | 0.2680 | 0.2693 | 0.5618 | 0.2006 |
| + CoordAtt only (on DCCA+MAL) | 1 | 0.2986 | 0.2584 | 0.5712 | 0.2461 |
| + DCCA+MAL (C0) | 1 | 0.2903 | 0.2589 | 0.5174 | 0.2382 |
| + old full (DHF+CoordAtt+DCCA r=.2+MAL γ2) | 3 | 0.2887±0.0112 | 0.2574±0.0144 | 0.5733±0.0081 | 0.2025±0.0211 |
| AttnRes v1 noCoordAtt | 3 | 0.2869±0.0092 | 0.2519±0.0212 | 0.5487±0.0285 | 0.2017±0.0176 |
| AttnRes v2 noCoordAtt | 1 (val only) | 0.2637 | — | — | — |

Table 3. Efficiency (FP32, 512×512, batch=1, pure forward; from benchmark JSON).

| Config | Params (M) | FLOPs (G) | Latency (ms) | FPS | Peak GPU mem (GB) |
|---|---:|---:|---:|---:|---:|
| Base | 42.85 | 81.28 | 12.03±0.41 | 83.1 | 0.260 |
| DCCA (r=0.20/0.30) | 45.88 | 93.46 | 14.68±0.61 / 15.11±0.57 | 68.1 / 66.2 | 0.270 |
| DHF (conv) | 44.18 | 82.45 | 15.37±1.56 | 65.1 | 0.271 |
| Full (old) | 47.21 | 94.62 | 17.71±1.81 | 56.5 | 0.282 |
| AttnRes noCoordAtt | 45.93 | 93.51 | 15.49±0.61 | 64.6 | 0.277 |

## 6. Error/size analysis text (replaces old unsupported claims)

- **Size**: clean_split_v2 original boxes (967 total): absolute area mean 15,767 px², median
  8,882 px²; COCO absolute-size buckets small=110 / medium=385 / large=472 (i.e., most boxes
  are medium/large under COCO absolute thresholds, not “small-target dominated”); relative
  area median 0.0339, 2D relative peak ≈125×112 px. Define the threshold explicitly and
  report APs/APm/APl, ARs/ARm/ARl separately; do not claim small-object improvement without
  size-group metrics.
- **False positives**: report explicit score threshold, matching IoU and all-images-v2 rule;
  negative test images (11) include strong lights (e.g., chandelier, sunset reflection),
  smoke/steam, vehicle lights, a red fire hydrant/hose, and **`fire_0_34.jpg`, which is
  visually a fire scene but has an old placeholder empty annotation (category 0) removed
  during training-data preparation**; clarify/label-verify it and report sensitivity to its
  inclusion. Full per-run FP breakdown: `revision/clean_test_report.md/json`; examples:
  `revision/figures/fp_examples_*.png`, `negative_test_images.png`.

## 7. Limitation / application wording (R1-14, R2-8)

> The dataset contains 780 unique source images (741 after perceptual deduplication), with
> only 74 original test images (87 instances); no independent external fire-monitoring
> dataset was available for cross-scene validation. Therefore, the results support
> potential applicability under the constructed data distribution rather than deployment
> readiness across urban, industrial, and forest environments. Absolute COCO AP is modest
> (≈0.24–0.30), and conclusions should focus on relative, protocol-controlled comparisons.
> Future work should validate on unseen videos/scenes with verified hard negatives.

## 8. Reference fixes

- [25] Shinde et al.: replace “dual-backbone CNN and Swin Transformer” with the actual title:
  “a dual-track YOLO-based network with multi-scale feature fusion for fire and smoke detection”
  (Digital Signal Processing, 172, 105875, 2026) — or add the correct CNN–Swin reference if intended.
- [31] in the Methodology attention-residual sentence: change to [27] (Attention Residuals,
  arXiv:2603.15031); [31] is ViT (Dosovitskiy et al., ICLR 2021). Verify [27] author list
  (Kimi Team / Guangyu Chen et al.) against arXiv.
- [28] DenseFormer: verify venue/year (arXiv:2402.02622 → NeurIPS 2024; old draft says ICLR
  Vienna 2024). Check [20]/[22] volume/pages via DOI.
