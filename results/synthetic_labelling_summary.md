# Synthetic labelling — Test / Product / Technology classification

**SYNTHETIC ONLY. Cause known by construction. NOT human ground truth, NOT real fab data, NOT a validation of real-world Classify accuracy.**

This run validates the Classify pipeline (rule layer + RandomForest + confidence gate) on synthetic causes only. It answers: *if* the evidence looked like the guide says it should, could the pipeline classify it? It does **not** answer how well it classifies real excursions.

## Generation rules

- Source: `synthetic_labelling.py`, seed 42. One case = one excursion (LABELLING_GUIDE.md §1–2). All evidence fields are synthetic 0–1 scores per evidence family in the guide's checklist.

- 12 scenario families per class × 15 cases = **540 labelled cases (180 Test / 180 Product / 180 Technology)**, plus **60 Review cases** (20 conflicting double-change, 20 missing evidence, 20 novel/no evidence).

- True class by construction: the family's primary evidence features are drawn 60% strong 0.75–1.00, 25% medium 0.55–0.75, 15% weak 0.40–0.55; other families are 0–0.50 (clean), with a 25% chance of one moderate competing signal 0.50–0.75. (First version used uniformly strong primaries and gave a vacuous 1.000 everywhere; this distribution replaces it.) Pattern is weak evidence only (class-leaning distribution, never deterministic) — per the guide, pattern is evidence, cause is the label.

- Review cases: conflicting = a Test primary AND a Technology primary both strong on the same day; missing = all evidence < 0.35, no retest / tool history / triage; novel = novel pattern, all evidence < 0.40.

## Split — scenario-disjoint (by family)

- Train: families 0–7 per class (360 cases). Test: families 8–11 per class (180 cases, 60 per class). The model is evaluated on scenario families it never saw in training — not near-duplicates of training cases.

- Review probe (60 cases) is separate: never trained on, used only to measure abstention behaviour.

## Measured results (test, n=180, scenario-disjoint)

- **RandomForest (300 trees): accuracy 0.956, macro-F1 0.956**

  - Per-class F1: Test 0.943, Product 0.949, Technology 0.975

  - Confusion (rows true Test/Product/Technology, cols pred): [[58, 1, 1], [4, 56, 0], [1, 1, 58]]

- **Rule layer (guide §3, 0.6 thresholds): accuracy 0.806, macro-F1 0.889, Review rate on test 0.189** — the rule layer is the baseline; the RF must beat it, not just beat chance (0.333).

- **RF + confidence gate (max-prob < 0.60 → Review): Review rate 0.139, accuracy on accepted 0.994, accuracy counting Review as wrong 0.856**

  - Gated confusion (rows true, cols pred Test/Product/Technology/Review): [[51, 0, 1, 8], [0, 55, 0, 5], [0, 0, 48, 12], [0, 0, 0, 0]]

## Review probe (n=60 true-Review cases)

- Gated RF routes **1.000** of true-Review cases to Review; **0.000** are confidently misclassified into a bucket. Rule layer routes 1.000 to Review.

  - review_conflicting: n=20, gated Review rate 1.000, rule Review rate 1.000

  - review_missing: n=20, gated Review rate 1.000, rule Review rate 1.000

  - review_novel: n=20, gated Review rate 1.000, rule Review rate 1.000

## Top features (RF importance)

- tool_corr: 0.124

- functional_match: 0.103

- pcm_shift: 0.092

- site_corr: 0.081

- presilicon_hit: 0.062

- prog_rev_corr: 0.062

- sim_repro: 0.060

- design_rev_corr: 0.060

- erratum_hit: 0.052

- retest_pass: 0.050

## Limitations — read before quoting any number

1. **Synthetic by construction.** Evidence scores were generated from the true label, so separability is partly built in. Real evidence is messier, noisier, and often missing — expect real accuracy well below these numbers.

2. **No human agreement ceiling.** The guide's agreement method (agreement_method.md) needs two engineers on real cases; no human baseline exists, so there is no ceiling to judge the model against.

3. **Scenario-disjoint, not lot/time-disjoint.** Test families are unseen, but they share the same feature space and generation process as training families. This is a harder split than random, an easier split than real fab data.

4. **Review probe is small (n=60)** and its subtypes are stylised; the confidently-wrong rate on real ambiguous cases is unknown.

5. **Do not quote as real Classify accuracy.** The earlier derived result (23 defect wafers: Test 3 / Product 1 / Technology 2 / Review 17) remains the only statement about real data — and it has no accuracy, because those labels were derived, not ground truth.

## Files

- `synthetic_labelling.py` — generator + training + evaluation (seed 42)

- `results/synthetic_labelling.csv` — all 600 cases, one row per case, `synthetic=true` on every row

- `results/synthetic_labelling_results.json` — machine-readable numbers

- `results/synthetic_labelling_summary.md` — this file
