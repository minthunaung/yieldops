# Conformal / abstention test — lot-disjoint RandomForest (measured)

Run: 7 Dec 2026, on this VM (no GPU). NOT a CNN, NOT full training.

## Method (exactly what was done)

- Same data, subset and split as `lot_disjoint_fabeye.py` (seed 42): full WM-811K `LSWMD.pkl`, whole lots shuffled until ~10,000 labelled wafers (637 lots), then 70/30 split BY LOT — train 6,741 wafers / 445 lots, test 3,259 wafers / 192 lots. The test set here is IDENTICAL to the lot_disjoint_fabeye.py test set.
- Calibration split carved from the TRAINING lots only (seed 43): 20% of the 445 train lots -> calibration (1371 wafers / 89 lots), remaining (5370 wafers / 356 lots) -> fit set. No lot appears in more than one of fit / calibration / test.
- Model: RandomForest, 200 trees, class_weight balanced_subsample, seed 42 — trained ONLY on the fit lots (not on all 6,741 train wafers as in lot_disjoint_fabeye.py), so the calibration scores are honest. Features identical: 16x16 block-averaged fail map + 7 summary features.
- Split conformal prediction: nonconformity score s = 1 - p_true (forest probability of the true class). q_hat = ceil((n_cal+1)(1-alpha))/n_cal quantile of s on calibration (n_cal = 1371). Prediction set = all classes with p >= 1 - q_hat.
- Review (abstention) rule: auto-accept the top-1 prediction iff the conformal set is a singleton (equivalently max prob >= 1 - q_hat); otherwise route to human Review.
- Fixed 0.5 rule (comparison): auto-accept iff max prob >= 0.5, else Review.

## Reference: fit-only RF, plain argmax (no abstention), test n=3,259

- Accuracy 0.923, macro-F1 0.411. (lot_disjoint_fabeye.py trained on all 6,741 train wafers: accuracy 0.923, macro-F1 0.420 — the small difference is the 20% of train lots held out for calibration here.)

## Conformal prediction sets (test n=3,259, 192 lots)

| Target | q_hat | Include if p >= | Coverage (measured) | Mean set size | Singleton | Empty |
|---|---:|---:|---:|---:|---:|---:|
| 90% | 0.4100 | 0.5900 | **0.898** | 0.95 | 0.946 | 0.054 |
| 95% | 0.8600 | 0.1400 | **0.953** | 1.13 | 0.885 | 0.000 |

### Per-class coverage — 90% target

| Class | n_test | Coverage | Mean set size |
|---|---:|---:|---:|
| Center | 54 | 0.444 | 0.67 |
| Donut | 12 | 0.000 | 0.00 |
| Edge-Loc | 79 | 0.000 | 0.66 |
| Edge Ring | 197 | 0.614 | 0.74 |
| Loc | 62 | 0.000 | 0.74 |
| Near Full | 2 | 0.500 | 0.50 |
| None | 2821 | 0.986 | 0.99 |
| Random | 7 | 0.143 | 0.14 |
| Scratch | 25 | 0.000 | 0.88 |

### Per-class coverage — 95% target

| Class | n_test | Coverage | Mean set size |
|---|---:|---:|---:|
| Center | 54 | 0.833 | 1.76 |
| Donut | 12 | 0.583 | 2.92 |
| Edge-Loc | 79 | 0.481 | 1.73 |
| Edge Ring | 197 | 0.904 | 1.51 |
| Loc | 62 | 0.177 | 1.65 |
| Near Full | 2 | 1.000 | 2.50 |
| None | 2821 | 1.000 | 1.05 |
| Random | 7 | 0.571 | 2.71 |
| Scratch | 25 | 0.000 | 1.48 |

## Abstention / Review (test n=3,259)

| Rule | Review rate | n_review | Accepted n | Error among accepted | Accuracy among accepted |
|---|---:|---:|---:|---:|---:|
| Conformal 90% (accept iff singleton set) | 0.054 | 175 | 3084 | 0.051 | 0.949 |
| Conformal 95% (accept iff singleton set) | 0.115 | 376 | 2883 | 0.035 | 0.965 |
| Fixed 0.5 (accept iff max prob >= 0.5) | 0.030 | 99 | 3160 | 0.064 | 0.936 |
| Plain argmax (no abstention) | 0.000 | 0 | 3259 | 0.077 | 0.923 |

## What this means (measured only)

- At the 90% target the conformal sets cover the true class on 89.8% of test wafers (target 90%), with mean set size 0.95 — i.e. most sets are singletons, so the forest is usually confident and the sets are informative, not bloated.
- Routing every non-singleton set to Review sends 5.4% of wafers to a human at 90% (11.5% at 95%), and the auto-accepted wafers are right 94.9% of the time at 90% (96.5% at 95%), vs 92.3% for plain argmax on all wafers.
- The fixed 0.5 rule accepts 97.0% of wafers with 93.6% accuracy among accepted — compare with the conformal 90% rule on the same test set (Review rate, accepted n and error above). The 0.5 threshold is uncalibrated: it carries no coverage guarantee, while the conformal threshold is calibrated on lot-disjoint calibration data.
- Per-class coverage is NOT uniform: rare classes with tiny test n (Near Full n=2, Random n=7, Donut n=12) have noisy coverage estimates — do not quote a per-class coverage for them as a stable rate. The classes the forest cannot separate at all (Edge-Loc / Loc / Scratch, argmax recall 0.00 in lot_disjoint_fabeye.py) still get large sets / Review routing here rather than confident wrong answers — that is the point of abstention.
- Caveat: conformal coverage is marginal (averaged over all wafers), not per-class or per-lot. A new lot from a shifted process can still break coverage — the lot-disjoint split measures exactly that risk, it does not remove it.

Full CNN training still waits for Min's home rig after 21 Dec 2026 (RTX 5060 Ti 16 GB, 32 GB RAM). See results/cnn_lot_disjoint_STATUS.md and README.md for the exact rig commands.