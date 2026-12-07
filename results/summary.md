# AIML yield-loss workflow — public-data demo (1-hour scope)

## What was actually measured (nothing invented)

| Step | Data | n | Split | Result |
|---|---|---|---|---|
| Wafer-pattern classification (RandomForest, 88 features) | WM-811K sample, 10 HF mirror shards | train 680 / test 170 | stratified RANDOM 80/20 | accuracy 0.941, macro-F1 0.579 |
| Majority-class ('None') baseline, same test set | same | test 170 | same | accuracy 0.865 |
| SECOM pass/fail (RandomForest) | SECOM, UCI CC BY 4.0 | train 1253 / test 314 | CHRONOLOGICAL 80/20 | accuracy 0.946, fail-F1 0.000, ROC-AUC 0.606 |
| Test / Product / Technology classification | — (no public labels exist) | 23 defect wafers in test | rule layer | NO ACCURACY — derived hypotheses only |

### Derived hypotheses (test set, defect wafers only)

| Hypothesis | Count | Meaning |
|---|---|---|
| Test | 3 | fix the measurement/test |
| Product | 1 | fix the design/spec |
| Technology | 2 | fix the process/tool |
| Review | 17 | human review — model abstains |

### Per-class F1, wafer-pattern test set

```
              precision    recall  f1-score   support

      Center       1.00      0.50      0.67         4
       Donut       1.00      1.00      1.00         2
    Edge-Loc       1.00      0.50      0.67         4
   Edge Ring       1.00      0.83      0.91         6
         Loc       0.50      0.25      0.33         4
   Near Full       0.00      0.00      0.00         0
        None       0.94      1.00      0.97       147
      Random       0.00      0.00      0.00         1
     Scratch       1.00      0.50      0.67         2

    accuracy                           0.94       170
   macro avg       0.72      0.51      0.58       170
weighted avg       0.93      0.94      0.93       170
```

### SECOM classification report (test set)

```
              precision    recall  f1-score   support

        pass       0.95      1.00      0.97       297
        fail       0.00      0.00      0.00        17

    accuracy                           0.95       314
   macro avg       0.47      0.50      0.49       314
weighted avg       0.89      0.95      0.92       314
```

## Honest limitations (read before quoting any number)

- **No lot-disjoint split was possible** for WM-811K here: the HF mirror carries no lot field. The split is stratified random, so scores may be inflated vs a lot-disjoint split. Published lot-disjoint reference (FabEye CNN, MIT): macro-F1 0.858, accuracy 96.5% — that is FabEye's result, not ours.
- **Rare patterns are nearly unlearnable in this sample**: Near Full n=1, Random n=4 in 850 labelled wafers. Per-class F1 for those classes is 0 by construction of the sample, not a model verdict.
- **Test/Product/Technology has no ground truth anywhere public.** The hypothesis counts above show the workflow shape only. Do not quote them as accuracy, share, or benchmark.
- **WM-811K source**: full Kaggle file (2.1 GB) was out of scope for a 1-hour demo, so this uses 10 shards (3,970 wafers) of the khaubeil/wm811k-demo-data Hugging Face mirror (precomputed per-wafer analysis derived from WM-811K). No licence is stated on that mirror; used for research with attribution to Wu, Jang & Chen (IEEE TSM 2015).
- **SECOM**: UCI Machine Learning Repository, CC BY 4.0, McCann & Johnston (2008), DOI 10.24432/C54305. Label 1 = fail (104), -1 = pass (1,463).
- **Synthetic fields** (site, program revision, temperature band, tool-fault flag, pre-silicon flag) are generated deterministically from the public sample_id. They are placeholders for real fab fields and are marked SYNTHETIC in summary.csv.
- **SECOM fail-F1 is 0.000 at the default 0.5 threshold**: the model ranks fails slightly above chance (ROC-AUC 0.606) but never calls one confidently — all 17 test fails were missed. That is a measured result, not a bug, and it is exactly why this workflow routes low-confidence cases to human Review instead of auto-decision.
- **Skipped / blocked**: full WM-811K download + CNN training, PHM 2018 data (blocked — Drive quota + registration), VCDiag proper (needs a full simulation flow), WM-400K (3.5 GB .pt tensors), conformal calibration, and any deployment/serving. See README.md.
## EXTENDED — whole pipeline (demo_extended.py)

See results/summary_extended.md for the full extended report. Headline numbers from the extended run:

- MixedWM38 multi-label: subset-acc 0.620, Hamming 0.931, macro-F1 0.894 (test n=7603).
- OpenTitan retrieval: top-1 0.750, top-3 0.893 on 28 hand-written queries.
- PHM 2018: BLOCKED (Drive quota + registration).
- SECOM drift: max PSI 3.623, 211 features >0.25.
- Prove+gate: 7801 decisions logged, 100%.
