# Lightweight LOT-DISJOINT evaluation — full WM-811K pickle, FabEye loader (measured)

Run: 7 Dec 2026, on this VM (no GPU). NOT a CNN, NOT full training.

- Loader: FabEye method — plain pd.read_pickle, pandas 2.1.4 + pandas/indexes shim, isolated .venv-pandas15. Source: https://github.com/anson10/FabEye (MIT, pandas>=2.0.0).
- Data: full WM-811K `LSWMD.pkl`, pandas DataFrame, shape (811457, 6), columns waferMap, dieSize, lotName, waferIndex, trianTestLabel, failureType. Licence CC0: Public Domain per Kaggle API. Attribution: Wu, Jang & Chen, IEEE TSM 2015.
- Labelled wafers in full file: see run output (172,950 in the paper).
- Subset: whole lots, shuffled (seed 42), accumulated until ~10000 labelled wafers: 637 lots, 10000 wafers.
- Split: LOT-DISJOINT 70/30 by lot — train 6741 wafers / 445 lots, test 3259 wafers / 192 lots. No lot in both splits.
- Features: fail map (value==2) padded/cropped to 64x64, block-averaged to 16x16 (256 features) + 7 summary features (overall/centre/edge/quadrant fail fractions).
- Model: RandomForest, 200 trees, class_weight balanced_subsample, seed 42.
- **LOT-DISJOINT test: accuracy 0.923, macro-F1 0.420** (majority 'None' baseline 0.866).
- RANDOM split, same subset/features: accuracy 0.928, macro-F1 0.573 (majority baseline 0.864).
- Lot-disjoint drop vs random on identical data: macro-F1 +0.152, accuracy +0.005.
- Comparison: FabEye RandomForest, lot-disjoint, radial-density features, macro-F1 0.717, accuracy 93.6% (FabEye's result, MIT, https://github.com/anson10/FabEye). FabEye CNN lot-disjoint: macro-F1 0.858, accuracy 96.5%. Our RandomForest uses coarser 16x16 features, so a lower score is expected — the point is the lot-disjoint measurement, not beating FabEye.
- Earlier random-split result (different data/features, 850 labelled HF-mirror sample, 88 features): accuracy 0.941, macro-F1 0.579. Do NOT compare that number directly to this lot-disjoint number — the honest comparison is the random-vs-lot-disjoint pair above, on identical subset and features.
- Test / Product / Technology: NOT evaluated — no public dataset labels it. See labelling/ guide.

```
              precision    recall  f1-score   support

      Center       0.79      0.61      0.69        54
       Donut       1.00      0.17      0.29        12
    Edge-Loc       0.00      0.00      0.00        79
   Edge Ring       0.99      0.75      0.85       197
         Loc       0.00      0.00      0.00        62
   Near Full       0.25      0.50      0.33         2
        None       0.92      1.00      0.96      2821
      Random       0.80      0.57      0.67         7
     Scratch       0.00      0.00      0.00        25

    accuracy                           0.92      3259
   macro avg       0.53      0.40      0.42      3259
weighted avg       0.88      0.92      0.90      3259

```

Full CNN training still waits for Min's home rig after 21 Dec 2026 (RTX 5060 Ti 16 GB, 32 GB RAM). See results/cnn_lot_disjoint_STATUS.md and README.md for the exact rig commands.