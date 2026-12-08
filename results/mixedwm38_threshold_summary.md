# MixedWM38 per-label threshold tuning

Measured by running `mixedwm38_threshold_tune.py` (8 Dec 2026, CPU only,
local, `.venv` Python, scikit-learn 1.9.1). Machine-readable version:
`results/mixedwm38_thresholds.json`. Nothing was tuned on the test set.
The demo artifact was not edited; VCDiag / Kaggle were not touched.

## Method

- **Base pipeline (baseline, default 0.50 thresholds):** `load_mixedwm38()` from `demo_extended.py`,
  184 features, RandomForest 150 trees,
  `class_weight=balanced_subsample`, seed 42, stratified-by-combo 80/20
  split, seed 42 — **train 30,412 / test 7,603**.
- **Tuning method (chosen): held-out validation split of TRAIN only.**
  Train was split a further 85/15, stratified by label combination,
  seed 43 — **sub-train 25,850 / validation 4,562**. A RandomForest with
  the same hyperparameters was trained on sub-train only.
- **Grid:** per-label thresholds 0.30–0.70 in steps of 0.05 (9 values),
  maximising that label's F1 on validation. Thresholds are independent
  per label, so this also maximises validation macro-F1. Tie-break:
  highest F1, then threshold closest to 0.50, then lower threshold.
- **Final model:** re-trained on the FULL train set (30,412, seed 42) and
  evaluated on the held-out test set (7,603) twice — default 0.50 (baseline)
  and the tuned thresholds. The test set was never used for tuning.

## Tuned thresholds

| Label | Threshold | Validation F1 (n) |
|---|---|---|
| Center | 0.50 | 0.923 (1,560) |
| Donut | 0.45 | 0.922 (1,440) |
| Edge-Loc | 0.45 | 0.884 (1,560) |
| Edge-Ring | 0.45 | 0.945 (1,440) |
| Loc | 0.45 | 0.906 (2,160) |
| Near-full | 0.50 | 1.000 (18) |
| Random | 0.50 | 0.795 (2,280) |
| Scratch | 0.30 | 0.856 (104) |

Three labels stay at 0.50 (Center, Near-full, Random); four drop to 0.45
(Donut, Edge-Loc, Edge-Ring, Loc); Scratch drops to 0.30 — its recall
was the weak point at 0.50 (validation F1 0.856 at 0.30 vs lower at 0.50).
Near-full's validation F1 of 1.000 rests on only 18 validation wafers;
do not over-read it.

## Validation scores (sub-train model, n = 4,562)

| Metric | @ 0.50 | Tuned | Change |
|---|---|---|---|
| Macro-F1 | 0.897 | **0.904** | +0.007 |
| Subset accuracy | 0.632 | 0.631 | −0.001 |
| Hamming accuracy | 0.933 | 0.933 | +0.000 |

## Test scores (full-train model, n = 7,603) — the held-out result

| Metric | Baseline @ 0.50 (this run) | Tuned | Change vs this run | Baseline as previously reported |
|---|---|---|---|---|
| Subset accuracy | 0.623 | 0.619 | −0.004 | 0.620 |
| Hamming accuracy | 0.931 | 0.932 | +0.001 | 0.931 |
| Hamming loss | 0.069 | 0.068 | −0.001 | 0.069 |
| Macro-F1 | 0.895 | **0.900** | +0.005 | 0.894 |

Exact label sets on test: baseline 4,736 / 7,603 (62.3%); tuned 4,707 / 7,603
(61.9%).

## Per-label F1 on test (baseline → tuned)

| Label | Support | Baseline F1 | Tuned F1 | Δ F1 | Tuned P / R |
|---|---|---|---|---|---|
| Center | 2,600 | 0.920 | 0.920 | 0.000 | 0.889 / 0.954 |
| Donut | 2,400 | 0.920 | 0.921 | +0.002 | 0.950 / 0.894 |
| Edge-Loc | 2,600 | 0.870 | 0.882 | +0.011 | 0.909 / 0.856 |
| Edge-Ring | 2,400 | 0.942 | 0.942 | +0.001 | 0.915 / 0.970 |
| Loc | 3,600 | 0.905 | 0.907 | +0.002 | 0.920 / 0.895 |
| Near-full | 30 | 0.967 | 0.967 | 0.000 | 0.967 / 0.967 |
| Random | 3,800 | 0.786 | 0.786 | 0.000 | 0.725 / 0.858 |
| Scratch | 173 | 0.852 | 0.875 | +0.022 | 0.929 / 0.827 |

## Comparison to baseline and interpretation

- **Macro-F1 improves a little, subset accuracy falls a little.**
  Tuning was optimised for per-label F1, and that is what improved:
  test macro-F1 0.895 → 0.900 (+0.005; validation predicted +0.007).
  Lowering thresholds trades precision for recall on four labels, which
  raises per-label F1 but adds extra labels to some wafers, so exact-set
  (subset) accuracy drops 0.623 → 0.619 (−0.004). Hamming accuracy is
  essentially unchanged (0.931 → 0.932).
- **Biggest wins are the two weakest labels at 0.50:** Scratch
  0.852 → 0.875 (+0.022; recall 0.751 → 0.827, precision 0.985 → 0.929)
  and Edge-Loc 0.870 → 0.882 (+0.011; recall 0.815 → 0.856). Random,
  the weakest label overall (0.786), was not helped — 0.50 was already
  its best validation threshold.
- **Net judgement:** the tuned thresholds are a small, honest win for
  per-label detection (the Diagnose use-case: find each pattern), at a
  small cost to exact-set accuracy. If the demo optimises for exact
  label sets, keep 0.50; if it optimises for finding every pattern
  present, use the tuned thresholds.
- **Reproduction note:** this run's baseline re-run gives subset 0.623 /
  Hamming 0.931 / macro-F1 0.895, vs the previously reported
  0.620 / 0.931 / 0.894 (`results/mixedwm38_diagnose.json`). Same
  pipeline, code and seeds; the ±0.003 difference is a re-run
  difference in this environment (scikit-learn 1.9.1 in the project
  `.venv`). All tuned-vs-baseline comparisons above use the same-run baseline so
  they are apples-to-apples; against the previously reported baseline the
  tuned result is subset −0.001, Hamming +0.001, macro-F1 +0.006.

## Limitations

- Thresholds were tuned on one 4,562-wafer validation split; Scratch
  (104 validation wafers) and Near-full (18) have small validation
  supports, so their thresholds are the least certain.
- Grid step 0.05 is coarse; a finer grid or OOB/CV probabilities could
  squeeze a little more, but the validation→test transfer (+0.007 →
  +0.005 macro-F1) already shows the gain is real but small.
- Same caveats as the baseline run: HF mirror, not the original dataset; random split
  (no lot field, so no lot-disjoint check); label-name order is
  alphabetical C2–C9, verified against spatial statistics.
