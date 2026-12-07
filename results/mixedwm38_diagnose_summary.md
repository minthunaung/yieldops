# MixedWM38 multi-label — Diagnose stage

Measured by running `mixedwm38_diagnose.py` (7 Dec 2026). Same model as
`demo_extended.py`, re-run here with the single-vs-mixed breakdown added.
Nothing is invented. Machine-readable version for the central demo:
`results/mixedwm38_diagnose.json` (same numbers; top-level keys listed at
the bottom).

## Model and data

- **Dataset:** MixedWM38, HF mirror
  `oliversinn/waferguard-dataset` (38,015 maps, 52×52, 8 label dims).
  Paper: Wang et al., IEEE Trans. Semicond. Manuf. 2020,
  doi:10.1109/TSM.2020.3020985. Original repo has no licence file; the
  HF mirror claims CC-BY-4.0 by the re-uploader, not the original author.
  Maps are partly GAN-generated per the paper and carry ~20% scattered
  fails on top of the pattern.
- **Model:** RandomForest, 150 trees, `class_weight=balanced_subsample`,
  seed 42. Features (184): 13×13 block-max fail mask + fail fraction +
  4 radial ring rates + 8 sector rates + max row/col fail rates.
- **Split:** stratified by label combination, 80/20, seed 42 —
  **30,412 train / 7,603 test**.
- **Label order:** C2–C9 alphabetical (Center, Donut, Edge-Loc,
  Edge-Ring, Loc, Near-full, Random, Scratch), verified against spatial
  statistics in `demo_extended.py`. If the name order were wrong, the
  per-label F1 values are unchanged, only the names swap.

## Headline results (test, n = 7,603)

| Metric | Measured | All-zero baseline |
|---|---|---|
| Subset accuracy (exact label set) | **0.620** | 0.026 |
| Hamming accuracy | **0.931** | — |
| Macro-F1 (mean of 8 per-label F1) | **0.894** | 0.000 |

- Exact label set: 4,716 / 7,603 (62.0%). Partial (≥1 true label, not
  exact): 2,706 (35.6%). Missed every true label: 381 (5.0%).
- Mean true labels missed per wafer: 0.284. Mean extra labels predicted
  per wafer: 0.270.

## Single-pattern vs mixed-pattern — the key Diagnose finding

| Test subset | n | Subset acc. | Hamming acc. | Macro-F1 | Mean true labels missed |
|---|---|---|---|---|---|
| Single pattern (1 label) | 1,403 | **0.818** | 0.964 | 0.878 | 0.098 |
| Mixed pattern (2+ labels) | 6,000 | **0.562** | 0.921 | 0.668 | 0.338 |
| No label | 200 | 1.000 (all predicted as no pattern) | 1.000 | n/a | — |

Mixed wafers are 79% of the test set (6,000 / 7,603) and are where the
exact-set score falls: 0.562 vs 0.818 single. Per-label F1, however,
barely falls on mixed wafers (see below) — the model usually finds
*most* of the labels and misses one, rather than failing outright.
That is why Diagnose must report a **label set with per-label
probabilities**, not one winning label: on mixed wafers the average
wafer loses 0.34 of its true labels, and 2,587 of 6,000 mixed wafers
are partial, not exact.

## Per-label results (test)

| Label | Support | Precision | Recall | F1 | F1 single | F1 mixed |
|---|---|---|---|---|---|---|
| Center | 2,600 | 0.892 | 0.952 | **0.921** | 0.894 | 0.923 |
| Donut | 2,400 | 0.970 | 0.872 | **0.918** | 0.909 | 0.919 |
| Edge-Loc | 2,600 | 0.935 | 0.810 | **0.868** | 0.865 | 0.868 |
| Edge-Ring | 2,400 | 0.928 | 0.956 | **0.942** | 0.936 | 0.942 |
| Loc | 3,600 | 0.949 | 0.863 | **0.904** | 0.876 | 0.905 |
| Near-full | 30 | 0.967 | 0.967 | **0.967** | 0.967 | n/a (no mixed wafers carry it) |
| Random | 3,800 | 0.729 | 0.845 | **0.783** | 0.729 | 0.787 |
| Scratch | 173 | 0.985 | 0.746 | **0.849** | 0.851 | n/a (no mixed wafers carry it) |

Weakest labels: **Random (F1 0.783, precision 0.729)** — the scattered
pattern overlaps the ~20% scattered fails present on every map — and
**Scratch (recall 0.746)**. Near-full's 0.967 rests on only 30 test
wafers; do not over-read it. Published reference (Wang et al.,
deformable CNN, original data): 93.20% average accuracy — that is
their result, not ours.

## Top label combinations (test)

Subset accuracy varies widely by combination — the model does not treat
all mixed patterns equally:

| Combination | n test | Subset acc. |
|---|---|---|
| Center+Edge-Loc+Random | 400 | 0.930 |
| Edge-Ring+Loc+Random | 200 | 0.825 |
| Center+Random | 200 | 0.775 |
| Donut+Edge-Ring+Loc+Random | 200 | 0.725 |
| Center+Edge-Ring+Random | 200 | 0.700 |
| Edge-Loc+Loc+Random | 200 | 0.655 |
| Center+Edge-Loc | 200 | 0.605 |
| Donut+Loc+Random | 200 | 0.530 |
| Center+Loc | 200 | 0.330 |
| Donut+Edge-Ring+Loc | 200 | 0.325 |

Hardest measured combos: **Center+Loc (0.330)** and
**Donut+Edge-Ring+Loc (0.325)** — overlapping centre/local signatures
that the 13×13 block features cannot separate cleanly. Easiest:
Center+Edge-Loc+Random (0.930), where the three signatures occupy
different regions of the wafer.

## Mixed-pattern examples (real test rows)

19 examples in the JSON (`examples_mixed`), one exact / partial /
missed-all per common mixed combination where each outcome exists.
Fail fraction is the measured fraction of failed dies on that wafer;
per-label probabilities are the RandomForest `predict_proba` values
for the true labels. A selection:

| True combo | Outcome | Predicted | Fail frac. | True-label probabilities |
|---|---|---|---|---|
| Center+Edge-Loc+Random | exact | Center+Edge-Loc+Random | 0.215 | Center 0.967, Edge-Loc 0.973, Random 0.893 |
| Center+Edge-Loc+Random | partial | Edge-Loc | 0.190 | Center 0.200, Edge-Loc 0.820, Random 0.487 |
| Edge-Ring+Loc+Random | exact | Edge-Ring+Loc+Random | 0.253 | Edge-Ring 0.900, Loc 0.913, Random 0.513 |
| Edge-Ring+Loc+Random | partial | Edge-Ring+Loc | 0.253 | Edge-Ring 0.967, Loc 0.967, Random 0.380 |
| Center+Loc | exact | Center+Loc | 0.231 | Center 0.787, Loc 0.933 |
| Center+Loc | missed-all | Donut+Random | 0.239 | Center 0.473, Loc 0.367 |
| Center+Random | partial | Center | 0.202 | Center 0.607, Random 0.447 |
| Donut+Edge-Ring+Loc | missed-all | Center+Edge-Loc | 0.243 | Donut 0.427, Edge-Ring 0.233, Loc 0.233 |
| Donut+Loc+Random | partial | Donut | 0.258 | Donut 0.953, Loc 0.407, Random 0.500 |

Pattern in the failures: the missed label is usually the one whose
probability sits just under 0.5 (Random 0.38–0.49, Loc 0.41, Center
0.47). That is a threshold / calibration question, not a missing-signal
question — a per-label threshold or conformal set (see the conformal
workstream) would keep those labels as candidates instead of dropping
them. The missed-all rows are the opposite: all true-label
probabilities are low (0.23–0.47), i.e. genuinely weak evidence, and
belong in human Review.

## How mixed evidence changes Diagnose vs single-pattern WM-811K

| | WM-811K (Detect / single-pattern) | MixedWM38 (Diagnose / mixed) |
|---|---|---|
| Output per wafer | One label (9-class argmax) + one confidence | **A set of labels, each with its own probability** |
| Measured | Lot-disjoint RF macro-F1 0.420 (10,000 wafers, 637 lots); random-split macro-F1 0.573. Per-class F1: Edge Ring 0.85, Center 0.69, Random 0.67, None 0.96, Donut 0.29, Near Full 0.33, Edge-Loc / Loc / Scratch 0.00 | Subset acc. 0.620, macro-F1 0.894; single 0.818 / mixed 0.562 subset acc. |
| What is lost if only the top label is passed on | Nothing — there is only one label | **The second (and third) cause.** An argmax-only Diagnose on a mixed wafer reports at most 1 of 2–3 patterns and silently drops the rest before Classify ever sees it |
| Evidence the demo should show | Winning pattern + confidence | Label set + per-label probabilities + per-label F1 (Random and Scratch are the weak ones) + exact / partial / missed status |

**Implication for Classify:** the rule layer must accept a label
**set**, not one label, and handle multi-cause evidence — e.g.
Edge-Ring + Scratch is two candidate causes, not one, and may map to
two different Test / Product / Technology hypotheses. If only the top
label is passed, the second cause is lost before the
Test/Product/Technology decision. Mixed wafers with a partial set
(43% of mixed test wafers) should carry a "partial evidence" flag into
Classify / the human gate, not a clean single-cause label.

## Limitations (honest)

- HF mirror, not the original dataset; licence claim is the
  re-uploader's. Label-name order is alphabetical C2–C9, verified
  against spatial statistics, not stated in the repo.
- Per-label F1 is a property of this mirror + simple 184-feature
  RandomForest, not of mixed-pattern recognition in general. A CNN
  (Wang et al. 93.20%) would score differently.
- Near-full (n=30) and Scratch (n=173) test supports are small.
- No lot field in MixedWM38, so no lot-disjoint split is possible
  here — unlike WM-811K, where lot-disjoint is 0.153 macro-F1 below
  random. These MixedWM38 numbers are random-split and may be
  inflated by near-duplicate wafers in the same way.
- The 0.5 per-label threshold is the RandomForest default, not tuned;
  the partial examples above show several true labels at 0.38–0.49.

## For the central integrator

- Read `results/mixedwm38_diagnose.json`. Top-level keys: `dataset`,
  `source_paper`, `licence_note`, `model`, `split`, `n_train`,
  `n_test`, `overall`, `baseline_all_zero`, `single_pattern`,
  `mixed_pattern`, `no_label_wafers`, `n_single_test`, `n_mixed_test`,
  `n_no_label_test`, `per_label` (list with `label`, `support_test`,
  `precision`, `recall`, `f1`, `f1_single`, `f1_mixed`,
  `support_single`, `support_mixed`), `top_combinations`,
  `examples_mixed` (each: `combo`, `outcome`, `test_row`,
  `true_labels`, `predicted_labels`, `fail_fraction`,
  `per_label_probability_of_true`), `diagnose_evidence_vs_single_pattern_wm811k`.
- Suggested demo copy: "Mixed patterns: exact set 62%, partial 36%,
  missed 5% — single-pattern wafers 82% exact, mixed wafers 56% exact.
  Show the label set, not one label."
- Script: `mixedwm38_diagnose.py` (re-runnable; ~2.5 min on this VM).
  Trial demo artifact was NOT edited, per instructions.
